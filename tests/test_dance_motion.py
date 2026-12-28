# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance task's motion loader and the retargeting helpers, without a simulator."""

import functools
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR
from rby1_lab.tasks.dance.mdp.motion import BASE_DOF_NAMES, DanceMotion, reference_limit_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "dance"))

MOTION = RBY1_LAB_ASSETS_DIR / "motions" / "test_groove.npz"
JOINTS = ["torso_5", "right_arm_0", "head_1"]
BODIES = ["link_right_arm_6", "link_torso_5"]


@pytest.fixture(scope="module")
def motion():
    return DanceMotion(MOTION, JOINTS, BODIES, "cpu")


@pytest.mark.unit
def test_motion_matches_the_file_at_frames_and_interpolates_between(motion):
    with np.load(MOTION) as data:
        names = [str(n) for n in data["dof_names"]]
        positions = data["dof_positions"][:, [names.index(n) for n in JOINTS]]
        base = data["dof_positions"][:, [names.index(n) for n in BASE_DOF_NAMES]]
    times = torch.tensor([0.0, 10 * motion.dt, 10.5 * motion.dt])
    sampled = motion.sample(motion.joint_pos, times).numpy()
    np.testing.assert_allclose(sampled[0], positions[0], atol=1e-6)
    np.testing.assert_allclose(sampled[1], positions[10], atol=1e-6)
    np.testing.assert_allclose(sampled[2], 0.5 * (positions[10] + positions[11]), atol=1e-6)
    np.testing.assert_allclose(motion.sample(motion.base_pose, times[1:2]).numpy()[0], base[10], atol=1e-6)


@pytest.mark.unit
def test_times_outside_the_motion_are_clipped_and_windows_have_their_shape(motion):
    end = motion.sample(motion.joint_pos, torch.tensor([motion.duration, motion.duration + 5.0, -1.0]))
    torch.testing.assert_close(end[0], end[1])
    torch.testing.assert_close(end[2], motion.joint_pos[0])
    window = motion.window(motion.joint_pos, torch.zeros(4), torch.tensor([0.0, 0.1, 0.5]))
    assert window.shape == (4, 3, len(JOINTS))


@pytest.mark.unit
def test_body_frame_base_velocity_and_keypoints(motion):
    # base velocity in the base frame: rotating it back by the yaw gives the world velocity
    yaw = motion.base_pose[:, 2]
    vb = motion.base_vel_b
    vx = torch.cos(yaw) * vb[:, 0] - torch.sin(yaw) * vb[:, 1]
    torch.testing.assert_close(vx, motion.base_vel_w[:, 0], atol=1e-5, rtol=0)
    # keypoints relative to the base: the chest stays about 1 m above the base whatever the path
    chest = motion.keypoints_b[:, BODIES.index("link_torso_5")]
    assert float(chest[:, 2].min()) > 0.8 and float(chest[:, :2].abs().max()) < 0.4


@pytest.mark.unit
def test_missing_joint_is_reported():
    with pytest.raises(ValueError, match="lacks"):
        DanceMotion(MOTION, ["no_such_joint"], BODIES, "cpu")


@pytest.mark.unit
def test_base_path_limiter_respects_its_limits():
    from retarget_dance import limit_base_path

    dt = 0.01
    t = np.arange(0.0, 6.0, dt)
    path = np.stack(
        [np.where(t > 1.0, 2.0, 0.0), np.zeros_like(t), 3.0 * np.sin(4.0 * t)], axis=1
    )  # a jump and a fast spin
    velocity, acceleration = np.array([0.8, 0.8, 1.5]), np.array([1.5, 1.5, 3.0])
    out = limit_base_path(path, dt, velocity, acceleration)
    world = np.gradient(out, dt, axis=0)
    speed = np.hypot(world[:, 0], world[:, 1])
    assert speed.max() <= np.hypot(0.8, 0.8) + 1e-6 and np.abs(world[:, 2]).max() <= 1.5 + 1e-6
    assert abs(out[-1, 0] - 2.0) < 0.05  # it gets there


@pytest.mark.unit
def test_base_path_limiter_keeps_every_wheel_below_its_limit():
    from motion_io import MECANUM_LX_LY, MECANUM_RADIUS, WHEEL_SPEED_LIMIT
    from retarget_dance import limit_base_path

    dt = 0.01
    t = np.arange(0.0, 8.0, dt)
    # a fast diagonal run while spinning: far beyond what the wheels allow
    path = np.stack([1.2 * t, 1.2 * t, 4.0 * t], axis=1)
    out = limit_base_path(
        path,
        dt,
        np.array([1.5, 1.5, 6.0]),
        np.array([3.0, 3.0, 12.0]),
        wheel_speed=WHEEL_SPEED_LIMIT * MECANUM_RADIUS,
        lever=MECANUM_LX_LY,
    )
    world = np.diff(out, axis=0) / dt
    yaw = out[1:, 2]
    vx = np.cos(yaw) * world[:, 0] + np.sin(yaw) * world[:, 1]
    vy = -np.sin(yaw) * world[:, 0] + np.cos(yaw) * world[:, 1]
    wheel = (np.abs(vx) + np.abs(vy) + MECANUM_LX_LY * np.abs(world[:, 2])) / MECANUM_RADIUS
    assert wheel.max() <= WHEEL_SPEED_LIMIT * 1.01


@pytest.mark.unit
def test_incenter_is_equally_far_from_the_edges_of_the_support_triangle():
    from motion_io import SUPPORT_POLYGON, support_edge_distances, support_incenter

    distances = support_edge_distances(support_incenter(SUPPORT_POLYGON), SUPPORT_POLYGON)
    np.testing.assert_allclose(distances, distances[0], atol=1e-12)
    assert distances[0] == pytest.approx(0.1514, abs=1e-4)


@pytest.mark.unit
def test_tools_and_task_share_the_support_polygon_and_its_edge_distances():
    from motion_io import SUPPORT_MARGIN, SUPPORT_POLYGON, ZMP_WINDOW, support_edge_distances

    from rby1_lab.tasks.dance.config.rby1 import dance_env_cfg
    from rby1_lab.tasks.dance.mdp.support_reaction import support_edge_distances as task_edge_distances

    assert SUPPORT_POLYGON == dance_env_cfg.SUPPORT_POLYGON
    assert pytest.approx(dance_env_cfg.ZMP_WINDOW_STEPS * dance_env_cfg.PHYSICS_DT) == ZMP_WINDOW
    assert dance_env_cfg.RBY1MDanceEnvCfg().rewards.tipping_margin.params["margin"] == SUPPORT_MARGIN
    points = np.array([[0.1, 0.02], [-0.2, 0.1], [0.3, -0.3]])
    expected = task_edge_distances(torch.tensor(points), SUPPORT_POLYGON).numpy()
    np.testing.assert_allclose(support_edge_distances(points, SUPPORT_POLYGON), expected, atol=1e-12)


def _stance(frames: int = 1) -> np.ndarray:
    from make_test_motion import DANCE_STANCE
    from motion_io import JOINT_NAMES

    return np.tile([DANCE_STANCE.get(name, 0.0) for name in JOINT_NAMES], (frames, 1))


@pytest.mark.unit
def test_zero_moment_point_of_a_still_robot_is_below_its_center_of_mass():
    from motion_io import COM_TARGET_X, load_floating_model, support_reaction, support_zmp

    model = load_floating_model()
    joint_pos, base_pose = _stance(20), np.tile([0.4, -0.2, 0.7], (20, 1))
    zmp = support_zmp(model, 100.0, joint_pos, base_pose)
    com = support_reaction(model, 100.0, joint_pos, base_pose)[2]
    np.testing.assert_allclose(zmp, np.broadcast_to(com[0, :2], zmp.shape), atol=1e-9)
    # the dance stance holds the center of mass where the retargeting does
    assert com[0, 0] == pytest.approx(COM_TARGET_X, abs=0.01) and abs(com[0, 1]) < 0.01


@pytest.mark.unit
def test_zero_moment_point_moves_against_the_base_acceleration():
    from motion_io import load_floating_model, support_reaction, support_zmp

    model = load_floating_model()
    fps, acceleration, yaw = 100.0, 2.0, 0.5 * np.pi
    t = np.arange(60) / fps
    # the base faces +y of the motion frame and accelerates along it: forward in its own frame
    base_pose = np.stack([np.zeros_like(t), 0.5 * acceleration * t**2, np.full_like(t, yaw)], axis=1)
    zmp = support_zmp(model, fps, _stance(len(t)), base_pose)
    com = support_reaction(model, fps, _stance(1), np.zeros((1, 3)))[2][0]
    expected = com[:2] - np.array([com[2] * acceleration / 9.81, 0.0])
    # every window, the first and the last included: the ends keep the full acceleration
    np.testing.assert_allclose(zmp, np.broadcast_to(expected, zmp.shape), atol=1e-4)


@pytest.mark.unit
def test_zero_moment_point_of_a_turning_robot_moves_outward():
    import pinocchio as pin
    from motion_io import JOINT_NAMES, load_floating_model, support_zmp

    model = load_floating_model()
    fps, rate, frames = 100.0, 2.0, 40
    t = np.arange(frames) / fps
    # the base turns about its own origin at a constant rate
    base_pose = np.stack([np.zeros_like(t), np.zeros_like(t), rate * t], axis=1)
    zmp = support_zmp(model, fps, _stance(frames), base_pose)
    data = model.createData()
    q = pin.neutral(model)
    q[[model.joints[model.getJointId(n)].idx_q for n in JOINT_NAMES]] = _stance(1)[0]
    pin.ccrba(model, data, q, np.zeros(model.nv))
    mass, com, inertia = data.Ig.mass, data.com[0], data.Ig.inertia
    # rigid body turning steadily, in the base frame about the base origin: the floor carries the weight and the
    # centripetal force of the center of mass, and the gyroscopic moment of the inertia about the center of mass
    omega = np.array([0.0, 0.0, rate])
    force = mass * (-model.gravity.linear + np.cross(omega, np.cross(omega, com)))
    moment = np.cross(com, force) + np.cross(omega, inertia @ omega)
    expected = np.array([-moment[1], moment[0]]) / force[2]
    np.testing.assert_allclose(zmp, np.broadcast_to(expected, zmp.shape), atol=1e-6)
    assert expected == pytest.approx([0.0920, -0.0043], abs=5e-4)
    assert com[:2] == pytest.approx([0.0593, -0.0038], abs=5e-4)  # where it is standing still


@pytest.mark.unit
def test_support_report_flags_a_motion_that_leaves_the_triangle():
    from motion_io import check_support

    fps = 100.0
    t = np.arange(200) / fps
    # 8 m/s^2 forward is more than the 6.5 the stance withstands
    base_pose = np.stack([np.where(t > 1.0, 4.0 * (t - 1.0) ** 2, 0.0), np.zeros_like(t), np.zeros_like(t)], axis=1)
    report = check_support(fps, _stance(len(t)), base_pose)
    assert report["min_support_margin_cm"] < 0.0 and report["outside_support_s"] > 0.5
    assert not report["within_tolerance"]
    assert report["min_support_margin_at_s"] > 1.0
    still = check_support(fps, _stance(len(t)), np.zeros((len(t), 3)))
    assert still["outside_support_s"] == 0.0 and still["min_support_margin_cm"] == still["static_com_margin_cm"]
    assert still["within_tolerance"]


@pytest.mark.unit
def test_reference_may_leave_the_support_triangle_within_the_tolerance():
    from motion_io import REFERENCE_MARGIN_TOLERANCE, check_support

    fps = 100.0
    t = np.arange(200) / fps
    # 7 m/s^2 forward for 0.2 s: just past the 6.5 the stance withstands, and brief
    speed = 7.0 * np.clip(t - 1.0, 0.0, 0.2)
    base_pose = np.stack([np.cumsum(speed) / fps, np.zeros_like(t), np.zeros_like(t)], axis=1)
    report = check_support(fps, _stance(len(t)), base_pose)
    assert 100.0 * REFERENCE_MARGIN_TOLERANCE < report["min_support_margin_cm"] < 0.0
    assert report["within_tolerance"]


@pytest.mark.unit
def test_forearm_frame_keeps_still_while_the_arm_is_straight():
    from retarget_dance import continuous_forearm_frames, limb_frame

    # an arm that bends in the x-z plane, straightens for 0.6 s and bends again; while it is straight the elbow
    # keypoint wanders a few millimeters around the line from shoulder to wrist, as an estimated pose does
    t = np.arange(0.0, 2.0, 0.01)
    flexion = np.clip(np.abs(t - 1.0) - 0.3, 0.0, None) * 2.0
    shoulder = np.zeros((len(t), 3))
    elbow = np.tile([0.0, 0.0, -0.3], (len(t), 1))
    elbow[:, 0] += 0.004 * np.cos(40.0 * t) * (flexion == 0.0)
    elbow[:, 1] += 0.004 * np.sin(40.0 * t) * (flexion == 0.0)
    wrist = elbow + 0.25 * np.stack([np.sin(flexion), np.zeros_like(t), -np.cos(flexion)], axis=1)
    frames = continuous_forearm_frames(shoulder, elbow, wrist, 0.35)
    naive = np.stack([limb_frame(a, b, c) for a, b, c in zip(shoulder, elbow, wrist, strict=True)])
    np.testing.assert_allclose(frames @ frames.transpose(0, 2, 1), np.tile(np.eye(3), (len(t), 1, 1)), atol=1e-9)
    bent = flexion > 0.4
    np.testing.assert_allclose(frames[bent], naive[bent], atol=1e-9)  # the elbow plane where there is one
    turn = lambda f: np.degrees(np.arccos(np.clip(np.sum(f[1:, :, 1] * f[:-1, :, 1], axis=1), -1.0, 1.0)))  # noqa: E731
    # the keypoints' elbow plane turns by whole turns in the straight phase; the frame keeps to a few degrees
    assert turn(naive).sum() > 720.0
    assert turn(frames).sum() < 10.0


@pytest.mark.unit
def test_hand_direction_from_the_forearm_joint_frame_survives_a_straight_arm(tmp_path):
    import json

    from retarget_dance import hand_in_forearm_joint_frame

    def rot_y(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    # the upper arm hangs down; the forearm bends about y, straightens for 0.6 s and bends again. The forearm
    # joint frame has x along the forearm and y along the elbow axis; the hand is bent 30 degrees off the
    # forearm, toward the frame's z, the whole time
    fps, t = 30.0, np.arange(0.0, 2.0, 1.0 / 30.0)
    flexion = np.clip(np.abs(t - 1.0) - 0.3, 0.0, None) * 2.0
    frames = np.stack([rot_y(np.pi / 2.0 - f) for f in flexion])  # x points down when the arm is straight
    arm = np.zeros((len(t), 3))
    fore = np.tile([0.0, 0.0, -0.3], (len(t), 1))
    hand = fore + 0.25 * frames[:, :, 0]
    bend = np.array([np.cos(np.radians(30.0)), 0.0, np.sin(np.radians(30.0))])
    knuckle = hand + 0.03 * frames @ bend
    names = [f"{side}{name}" for side in ("Left", "Right") for name in ("Arm", "ForeArm", "Hand", "HandMiddle1")]
    positions = np.tile(np.stack([arm, fore, hand, knuckle], axis=1), (1, 2, 1))
    rotations = np.tile(np.stack([frames] * 4, axis=1), (1, 2, 1, 1))
    path = tmp_path / "keypoints.npz"
    np.savez(
        path,
        times=t,
        positions=positions,
        rotations=rotations,
        joint_names=np.array(names),
        metadata=json.dumps({"fps": fps}),
    )
    directions, spread = hand_in_forearm_joint_frame(path, 100.0, 0.0)
    left = directions["left"] / np.linalg.norm(directions["left"], axis=1, keepdims=True)
    # forearm axis, elbow normal (upper arm x forearm = +y here), their cross product: the bend lies along the third
    np.testing.assert_allclose(
        left, np.tile([np.cos(np.radians(30.0)), 0.0, -np.sin(np.radians(30.0))], (len(left), 1)), atol=1e-6
    )
    assert spread["left"] < 0.1
    np.savez(path, times=t, positions=positions, joint_names=np.array(names), metadata=json.dumps({"fps": fps}))
    assert hand_in_forearm_joint_frame(path, 100.0, 0.0) is None


@pytest.mark.unit
def test_models_keep_to_the_ranges_the_robot_core_enforces(older_core_urdf_dir):
    from xml.etree import ElementTree

    from motion_io import DEFAULT_URDF, core_joint_limits, load_model

    older_core_urdf = older_core_urdf_dir / DEFAULT_URDF.name
    core = core_joint_limits(older_core_urdf)
    urdf = {
        joint.get("name"): (float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper")))
        for joint in ElementTree.parse(DEFAULT_URDF).getroot().findall("joint")
        if joint.get("type") == "revolute"
    }
    model = load_model(older_core_urdf)
    assert core, "the reference URDF is wider than the older core somewhere"
    for name, (lower, upper) in core.items():
        assert urdf[name][0] < lower and upper < urdf[name][1], name
        index = model.joints[model.getJointId(name)].idx_q
        assert model.lowerPositionLimit[index] == pytest.approx(lower)
        assert model.upperPositionLimit[index] == pytest.approx(upper)


@pytest.mark.unit
def test_model_cache_ignores_how_the_urdf_is_named(monkeypatch):
    from motion_io import DEFAULT_URDF, core_joint_limits, effort_limits, load_floating_model

    for loader in (load_floating_model, effort_limits, core_joint_limits):
        assert loader() is loader(DEFAULT_URDF) is loader(str(DEFAULT_URDF)), loader.__name__
    monkeypatch.chdir(DEFAULT_URDF.parent)
    assert load_floating_model(DEFAULT_URDF.name) is load_floating_model()


@pytest.mark.unit
def test_missing_core_ranges_are_reported(tmp_path):
    import shutil
    import warnings

    import pinocchio as pin
    from motion_io import DEFAULT_URDF, check_motion, core_joint_limits, core_limits_listed, joint_limits, load_model

    # a URDF copy without the core's ranges next to it
    copy = tmp_path / DEFAULT_URDF.name
    shutil.copy(DEFAULT_URDF, copy)
    with pytest.warns(UserWarning, match="no core joint ranges") as caught:
        model = load_model(copy)
        load_model(copy)
    assert [str(w.message) for w in caught].count(str(caught[0].message)) == 1, "warned once per URDF"
    # the whole path: the copy has the file name of the listed URDF
    assert str(copy.resolve()) in str(caught[0].message)
    assert not core_limits_listed(copy) and core_joint_limits(copy) == {}
    plain = pin.buildModelFromUrdf(str(DEFAULT_URDF))
    np.testing.assert_array_equal(np.stack(joint_limits(model)), np.stack(joint_limits(plain)))
    still = _stance(5), np.zeros((5, 3))
    unlisted = check_motion(model, 100.0, *still, copy)
    assert unlisted["limits"]["core_limits_applied"] is False
    assert unlisted["verdict"]["warnings"] == ["core_limits"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert core_limits_listed()
        assert check_motion(load_model(), 100.0, *still)["limits"]["core_limits_applied"] is True


@pytest.mark.unit
def test_joint_value_names_the_unknown_joint():
    from motion_io import DRIVE_PEAK_TORQUE, joint_value

    with pytest.raises(KeyError, match="gripper_finger_r1"):
        joint_value(DRIVE_PEAK_TORQUE, "gripper_finger_r1")


@pytest.mark.unit
def test_write_motion_refuses_a_model_with_other_limits(tmp_path):
    from motion_io import load_model, write_motion

    model = load_model()
    model.upperPositionLimit[model.joints[model.getJointId("right_arm_3")].idx_q] -= 0.1
    path = tmp_path / "motion.npz"
    with pytest.raises(ValueError, match=r"\['right_arm_3'\].*load_model\(urdf\)"):
        write_motion(path, 100.0, _stance(5), np.zeros((5, 3)), {}, model)
    assert not path.exists()


@pytest.mark.unit
def test_write_motion_refuses_a_model_with_other_kinematics(tmp_path):
    import shutil

    from motion_io import CORE_LIMITS_FILE, DEFAULT_URDF, load_model, write_motion

    path = tmp_path / "motion.npz"
    # the URDF's limits, the right arm 1 cm longer above the elbow
    longer = load_model()
    joint = longer.getJointId("right_arm_3")
    placement = longer.jointPlacements[joint].copy()
    placement.translation = placement.translation + np.array([0.0, 0.0, -0.01])
    longer.jointPlacements[joint] = placement
    with pytest.raises(ValueError, match=r"\['link_right_arm_3', 'link_right_arm_6'\].*load_model\(urdf\)"):
        write_motion(path, 100.0, _stance(5), np.zeros((5, 3)), {}, longer)

    # a URDF whose head_0 turns about y, with the core's ranges next to it: the same limits, and the same poses until
    # the joint turns
    head_0 = '<joint name="head_0" type="revolute">'
    text = DEFAULT_URDF.read_text()
    start = text.index(head_0)
    end = text.index("</joint>", start)
    assert text[start:end].count('<axis xyz="0 0 1" />') == 1
    copy = tmp_path / DEFAULT_URDF.name
    copy.write_text(text[:start] + text[start:end].replace('<axis xyz="0 0 1" />', '<axis xyz="0 1 0" />') + text[end:])
    shutil.copy(DEFAULT_URDF.parent / CORE_LIMITS_FILE, tmp_path / CORE_LIMITS_FILE)
    with pytest.raises(ValueError, match=r"\['link_head_1'\]"):
        write_motion(path, 100.0, _stance(5), np.zeros((5, 3)), {}, load_model(copy))
    assert not path.exists()


@pytest.mark.unit
def test_written_motion_reads_back(tmp_path):
    import json

    from motion_io import BODY_NAMES, JOINT_NAMES, forward_kinematics, load_model, write_motion

    fps, frames, rate = 100.0, 30, 0.8
    t = np.arange(frames) / fps
    yaw = 0.3 + rate * t
    # the base drives and turns at constant rates
    base_pose = np.stack([0.4 * t, -0.2 * t, yaw], axis=1)
    joint_pos = _stance(frames)
    path = tmp_path / "motion.npz"
    report = write_motion(path, fps, joint_pos, base_pose, {"source": "test"})

    keypoints = [name for name in BODY_NAMES if name != "base"]
    motion = DanceMotion(path, list(JOINT_NAMES), keypoints, "cpu")
    np.testing.assert_allclose(motion.joint_pos.numpy(), joint_pos, atol=1e-6)
    np.testing.assert_allclose(motion.base_pose.numpy(), base_pose, atol=1e-6)
    positions, _ = forward_kinematics(load_model(), joint_pos, base_pose)
    offsets = positions[:, [BODY_NAMES.index(name) for name in keypoints]] - positions[:, None, 0]
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    in_base = np.stack(
        [
            cos * offsets[..., 0] + sin * offsets[..., 1],
            -sin * offsets[..., 0] + cos * offsets[..., 1],
            offsets[..., 2],
        ],
        axis=-1,
    )
    np.testing.assert_allclose(motion.keypoints_b.numpy(), in_base, atol=1e-5)

    # the body arrays DanceMotion does not load
    with np.load(path) as data:
        base = [str(name) for name in data["body_names"]].index("base")
        rotation = data["body_rotations"][:, base]
        linear = data["body_linear_velocities"][:, base]
        angular = data["body_angular_velocities"][:, base]
        metadata = json.loads(str(data["metadata"]))
    rotation = rotation * np.sign(rotation[:, :1])  # q and -q are the same rotation
    expected = np.stack([np.cos(yaw / 2.0), 0.0 * yaw, 0.0 * yaw, np.sin(yaw / 2.0)], axis=1)  # w, x, y, z
    np.testing.assert_allclose(rotation, expected, atol=1e-6)
    np.testing.assert_allclose(linear, np.tile([0.4, -0.2, 0.0], (frames, 1)), atol=1e-5)
    np.testing.assert_allclose(angular[1:-1], np.tile([0.0, 0.0, rate], (frames - 2, 1)), atol=1e-5)
    assert not angular[0].any() and not angular[-1].any()
    assert metadata["source"] == "test" and metadata["feasibility"] == report


@pytest.mark.unit
def test_base_link_inertial_comes_from_the_urdf():
    from motion_io import base_inertial

    mass, com = base_inertial()
    # Model M base as weighed (rby1-sdk measured-mass URDF)
    assert mass == pytest.approx(89.66, abs=0.01)
    assert com.shape == (3,) and com[0] < 0.0


@pytest.mark.unit
def test_fixed_part_holds_the_base_and_the_wheels():
    import pinocchio as pin
    from motion_io import DEFAULT_URDF, JOINT_NAMES, base_inertial, fixed_part_inertial, load_floating_model
    from retarget_dance import reduced_model

    full, model = reduced_model(DEFAULT_URDF)
    mass, com = fixed_part_inertial(model)
    base_mass, base_com = base_inertial()
    wheels = [full.inertias[full.getJointId(name)].mass for name in ("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl")]
    # the retargeter's model locks the wheels onto the base link: 89.660 kg and four wheels of 2.544 kg
    assert mass == pytest.approx(base_mass + sum(wheels), abs=1e-9) and mass == pytest.approx(99.837, abs=1e-3)
    assert com[0] == pytest.approx(-0.0484, abs=1e-4)
    # in the model with the wheels as joints the root holds the base link alone
    full_mass, full_com = fixed_part_inertial(full)
    assert full_mass == pytest.approx(base_mass, abs=1e-9)
    np.testing.assert_allclose(full_com, base_com, atol=1e-12)
    # the upper body (Pinocchio's center of mass leaves the root out) plus the fixed part is the free-base model's
    q = pin.neutral(model)
    q[[model.joints[model.getJointId(name)].idx_q for name in JOINT_NAMES]] = _stance(1)[0]
    upper_mass = pin.computeTotalMass(model)
    whole = (upper_mass * pin.centerOfMass(model, model.createData(), q) + mass * com) / (upper_mass + mass)
    floating = load_floating_model()
    q_floating = pin.neutral(floating)
    q_floating[[floating.joints[floating.getJointId(name)].idx_q for name in JOINT_NAMES]] = _stance(1)[0]
    np.testing.assert_allclose(whole, pin.centerOfMass(floating, floating.createData(), q_floating), atol=1e-9)


@pytest.mark.unit
def test_dance_stance_statics_are_pinned():
    import pinocchio as pin
    from motion_io import JOINT_NAMES, load_floating_model, repeated_peak_torque, support_edge_distances, torque_limit

    # the statics of the dance stance on the measured-mass URDF (2026-12-01), the figures the docstrings of
    # motion_io.DANCE_STANCE and COM_TARGET_X are to quote (173 kg; torso_1 150 of 647 N*m; COM 5.9 cm ahead, 13.4 cm
    # from the slanted edges; 1.7 N*m per mm): a URDF change that moves them fails here
    model = load_floating_model()
    data = model.createData()
    q = pin.neutral(model)
    q[[model.joints[model.getJointId(name)].idx_q for name in JOINT_NAMES]] = _stance(1)[0]
    torso_1 = abs(pin.computeGeneralizedGravity(model, data, q)[model.joints[model.getJointId("torso_1")].idx_v])
    com = pin.centerOfMass(model, data, q)
    assert pin.computeTotalMass(model) == pytest.approx(173.0, abs=0.1)
    assert torso_1 == pytest.approx(150.0, abs=2.0)
    assert (torque_limit("torso_1"), repeated_peak_torque("torso_1")) == (647.0, 333.0)
    assert com[0] == pytest.approx(0.059, abs=0.001)
    assert 100.0 * support_edge_distances(com[:2]).min() == pytest.approx(13.4, abs=0.3)
    # what holding the center of mass further forward costs torso_1 [N*m per mm], leaning the body above it a little
    index = model.joints[model.getJointId("torso_1")]
    leaned = q.copy()
    leaned[index.idx_q] += 1e-4
    lean_torque = abs(pin.computeGeneralizedGravity(model, data, leaned)[index.idx_v])
    lean_com = pin.centerOfMass(model, data, leaned)[0]
    assert abs(lean_torque - torso_1) / abs(1000.0 * (lean_com - com[0])) == pytest.approx(1.70, abs=0.01)


@pytest.mark.unit
def test_link_torques_of_a_still_robot_are_its_gravity_torques():
    import pinocchio as pin
    from motion_io import JOINT_NAMES, link_torques, load_floating_model, load_model

    joint_pos = _stance(5)
    torques = link_torques(load_floating_model(), 100.0, joint_pos, np.tile([0.3, -0.1, 0.8], (5, 1)))
    model = load_model()
    data = model.createData()
    q = pin.neutral(model)
    q[[model.joints[model.getJointId(n)].idx_q for n in JOINT_NAMES]] = joint_pos[0]
    gravity = pin.computeGeneralizedGravity(model, data, q)[
        [model.joints[model.getJointId(n)].idx_v for n in JOINT_NAMES]
    ]
    np.testing.assert_allclose(torques, np.broadcast_to(gravity, torques.shape), atol=1e-6)


@pytest.mark.unit
def test_link_torques_carry_the_base_acceleration():
    import pinocchio as pin
    from motion_io import JOINT_NAMES, link_torques, load_floating_model, load_model

    fps, acceleration = 100.0, 2.0
    t = np.arange(40) / fps
    # the base drives forward without turning: to the links that is gravity tilted backwards
    base_pose = np.stack([0.5 * acceleration * t**2, np.zeros_like(t), np.zeros_like(t)], axis=1)
    torques = link_torques(load_floating_model(), fps, _stance(len(t)), base_pose)
    model = load_model()
    model.gravity.linear = np.array([-acceleration, 0.0, -9.81])
    data = model.createData()
    q = pin.neutral(model)
    q[[model.joints[model.getJointId(n)].idx_q for n in JOINT_NAMES]] = _stance(1)[0]
    expected = pin.computeGeneralizedGravity(model, data, q)[
        [model.joints[model.getJointId(n)].idx_v for n in JOINT_NAMES]
    ]
    # every frame, the first and the last included
    np.testing.assert_allclose(torques, np.broadcast_to(expected, torques.shape), atol=1e-3)


@pytest.mark.unit
def test_link_torque_of_one_accelerating_joint_is_its_mass_matrix_column():
    import pinocchio as pin
    from motion_io import JOINT_NAMES, link_torques, load_floating_model, load_model

    fps, acceleration, frames = 100.0, 30.0, 41
    middle = frames // 2
    t = (np.arange(frames) - middle) / fps
    joint = JOINT_NAMES.index("right_arm_3")
    joint_pos = _stance(frames)
    joint_pos[:, joint] += 0.5 * acceleration * t**2  # at rest in the middle frame
    torques = link_torques(load_floating_model(), fps, joint_pos, np.zeros((frames, 3)))
    model = load_model()
    data = model.createData()
    q = pin.neutral(model)
    q[[model.joints[model.getJointId(n)].idx_q for n in JOINT_NAMES]] = joint_pos[middle]
    v_index = [model.joints[model.getJointId(n)].idx_v for n in JOINT_NAMES]
    gravity = pin.computeGeneralizedGravity(model, data, q)[v_index]
    mass = pin.crba(model, data, q)
    mass = np.triu(mass) + np.triu(mass, 1).T
    np.testing.assert_allclose(torques[middle] - gravity, mass[v_index, v_index[joint]] * acceleration, atol=1e-6)


@pytest.mark.unit
def test_torque_report_counts_the_time_above_the_repeated_rating():
    from motion_io import JOINT_NAMES, repeated_peak_torque, torque_limit, torque_report

    fps = 100.0
    torque = np.zeros((200, len(JOINT_NAMES)))
    i = JOINT_NAMES.index("torso_1")
    torque[:30, i] = repeated_peak_torque("torso_1") + 1.0  # 0.3 s above the repeated rating
    torque[100, i] = -torque_limit("torso_1")  # one sample at the momentary rating
    report = torque_report(torque, fps)
    # the sample at the momentary rating is above the repeated one too
    assert report["time_above_repeated_rating_s"] == {"torso_1": pytest.approx(0.31)}
    assert report["peak_over_momentary_rating"]["torso_1"] == pytest.approx(1.0)
    assert next(iter(report["peak_over_momentary_rating"])) == "torso_1"


@pytest.mark.unit
def test_torque_limit_rows_are_the_torques_of_the_step():
    import pinocchio as pin
    from motion_io import DEFAULT_URDF, JOINT_NAMES
    from retarget_dance import JointTorqueLimit, reduced_model

    _, model = reduced_model(DEFAULT_URDF)
    ids = [model.getJointId(name) for name in JOINT_NAMES]
    limit = JointTorqueLimit(model, ids, list(JOINT_NAMES), margin=0.0)
    rng = np.random.default_rng(0)
    q = pin.neutral(model) + rng.uniform(-0.3, 0.3, model.nq)
    limit.v_prev = rng.uniform(-1.0, 1.0, model.nv)
    limit.base_acceleration = np.array([1.5, -0.5])
    dt, n = 0.01, len(JOINT_NAMES)
    G, h = limit.compute_qp_inequalities(q, dt)
    keep = limit.v_prev * dt
    link_keep, drive_keep = limit.torques(q, limit.v_prev, np.zeros(model.nv))
    assert np.all(np.abs(link_keep) <= limit.gear) and np.all(np.abs(drive_keep) <= limit.drive)
    # keeping the velocity is allowed when its torques are
    assert np.all(G @ keep <= h + 1e-9)
    for scale in (0.002, 0.05):
        # one joint accelerates at a time: the rows count each joint's own acceleration
        for joint in rng.choice(n, 4, replace=False):
            step = keep.copy()
            step[limit.v_index[joint]] += rng.uniform(-scale, scale) * dt
            link, drive = limit.torques(q, limit.v_prev, (step / dt - limit.v_prev) / dt)
            np.testing.assert_allclose(link_keep[joint] + G[joint] @ (step - keep) / dt**2, link[joint], atol=1e-6)
            np.testing.assert_allclose(
                drive_keep[joint] + G[2 * n + joint] @ (step - keep) / dt**2, drive[joint], atol=1e-6
            )
            inside = abs(link[joint]) <= limit.gear[joint] and abs(drive[joint]) <= limit.drive[joint]
            rows = [joint, n + joint, 2 * n + joint, 3 * n + joint]
            assert bool(np.all(G[rows] @ step <= h[rows] + 1e-9)) == inside


@pytest.mark.unit
def test_drive_torque_adds_rotor_and_friction():
    from motion_io import drive_parameters, drive_torque

    from rby1_lab.assets import rby1_drive_data

    names = ["right_arm_3", "left_arm_6", "torso_1"]
    groups = [rby1_drive_data.drive_group(name) for name in names]
    rotor, coulomb, viscous = drive_parameters(names)
    assert rotor.tolist() == [rby1_drive_data.ROTOR_INERTIA[group] for group in groups]
    assert coulomb.tolist() == [rby1_drive_data.COULOMB_FRICTION[group] for group in groups]
    assert viscous.tolist() == [rby1_drive_data.VISCOUS_FRICTION[group] for group in groups]
    link, acceleration = np.full(3, 10.0), np.full(3, 2.0)
    for speed in (1.0, -1.0, 0.0):
        velocity = np.full(3, speed)
        # Coulomb friction is a smooth sign that is full beyond a few hundredths of a rad/s
        expected = link + rotor * acceleration + viscous * velocity + coulomb * np.tanh(velocity / 0.02)
        np.testing.assert_allclose(drive_torque(link, velocity, acceleration, rotor, coulomb, viscous), expected)
    # right_arm_3 (rotor 0.5): the link's 10 N*m plus the rotor's 1 at rest, its friction on top when it moves
    elbow = drive_parameters(["right_arm_3"])
    assert drive_torque(10.0, 0.0, 2.0, *elbow)[0] == pytest.approx(11.0)
    assert drive_torque(10.0, 1.0, 2.0, *elbow)[0] == pytest.approx(11.0 + viscous[0] + coulomb[0])
    assert drive_torque(10.0, -1.0, 2.0, *elbow)[0] == pytest.approx(11.0 - viscous[0] - coulomb[0])
    # inside the smooth band: at 0.01 rad/s the Coulomb friction is tanh(0.5) = 0.462 of its full value
    assert drive_torque(10.0, 0.01, 2.0, *elbow)[0] == pytest.approx(11.0 + 0.01 * viscous[0] + 0.46212 * coulomb[0])


@pytest.mark.unit
def test_torque_limit_and_check_use_the_same_torques():
    import pinocchio as pin
    from motion_io import DEFAULT_URDF, JOINT_NAMES, drive_torques, link_torques, load_floating_model
    from retarget_dance import JointTorqueLimit, reduced_model

    fps, frames, frame = 100.0, 41, 20
    t = (np.arange(frames) / fps)[:, None]
    rng = np.random.default_rng(1)
    start_velocity, acceleration = rng.uniform(-1.0, 1.0, len(JOINT_NAMES)), rng.uniform(-20.0, 20.0, len(JOINT_NAMES))
    joint_pos = _stance(frames) + start_velocity * t + 0.5 * acceleration * t**2
    # the base accelerates without turning: to the limiter that is gravity tilted against it
    base_acceleration = np.array([1.5, -0.5])
    base_pose = np.concatenate([0.5 * base_acceleration * t**2, np.zeros((frames, 1))], axis=1)
    link = link_torques(load_floating_model(), fps, joint_pos, base_pose)
    drive = drive_torques(link, fps, joint_pos)

    _, model = reduced_model(DEFAULT_URDF)
    ids = [model.getJointId(name) for name in JOINT_NAMES]
    limit = JointTorqueLimit(model, ids, list(JOINT_NAMES), margin=0.0)
    limit.base_acceleration = base_acceleration
    q, v, a = pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
    q[[model.joints[i].idx_q for i in ids]] = joint_pos[frame]
    v[limit.v_index] = start_velocity + acceleration * t[frame]
    a[limit.v_index] = acceleration
    limit_link, limit_drive = limit.torques(q, v, a)
    np.testing.assert_allclose(limit_link, link[frame], atol=1e-6)
    np.testing.assert_allclose(limit_drive, drive[frame], atol=1e-6)


@pytest.mark.unit
def test_joint_derivatives_hold_the_acceleration_at_the_ends():
    from motion_io import JOINT_NAMES, _floating_motion, joint_derivatives, load_floating_model

    fps, frames = 100.0, 10
    t = (np.arange(frames) / fps)[:, None]
    acceleration = np.random.default_rng(2).uniform(-30.0, 30.0, len(JOINT_NAMES))
    joint_pos = _stance(frames) + 0.5 * acceleration * t**2
    velocity, joint_acceleration = joint_derivatives(joint_pos, fps)
    # exact on every frame for a constant acceleration, the first two and the last two included
    np.testing.assert_allclose(velocity, acceleration * t, atol=1e-9)
    np.testing.assert_allclose(joint_acceleration, np.broadcast_to(acceleration, joint_pos.shape), atol=1e-9)
    # the same rule as the free-base motion the link torques are computed from
    model = load_floating_model()
    v_index = [model.joints[model.getJointId(name)].idx_v for name in JOINT_NAMES]
    _, floating_velocity, floating_acceleration = _floating_motion(model, fps, joint_pos, np.zeros((frames, 3)))
    np.testing.assert_allclose(floating_velocity[:, v_index], velocity, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(floating_acceleration[:, v_index], joint_acceleration, rtol=0.0, atol=1e-12)

    # two frames: the velocity of the one step and no acceleration; one frame: neither
    velocity, joint_acceleration = joint_derivatives(joint_pos[:2], fps)
    np.testing.assert_array_equal(velocity, np.tile((joint_pos[1] - joint_pos[0]) / (1.0 / fps), (2, 1)))
    assert not joint_acceleration.any()
    velocity, joint_acceleration = joint_derivatives(joint_pos[:1], fps)
    assert velocity.shape == joint_acceleration.shape == (1, len(JOINT_NAMES))
    assert not velocity.any() and not joint_acceleration.any()


@pytest.mark.unit
def test_speed_check_keeps_the_stored_velocity(tmp_path):
    from motion_io import BASE_DOF_NAMES, JOINT_NAMES, joint_limits, load_model, write_motion

    fps, frames = 100.0, 30
    joint = JOINT_NAMES.index("right_arm_1")
    limit = joint_limits(load_model())[2][joint]
    t = np.arange(frames) / fps
    # starts at 0.9 of the URDF speed and brakes to rest: the one-sided stored speed of the first frame is lower
    start, braking = 0.9 * limit, 0.9 * limit / t[-1]
    joint_pos = _stance(frames)
    joint_pos[:, joint] += start * t - 0.5 * braking * t**2
    path = tmp_path / "motion.npz"
    report = write_motion(path, fps, joint_pos, np.zeros((frames, 3)), {})
    with np.load(path) as data:
        stored = data["dof_velocities"][:, len(BASE_DOF_NAMES) + joint]
    assert report["peak_speed_ratio"]["right_arm_1"] == round(float(np.abs(stored).max() / limit), 3)
    assert report["peak_speed_ratio"]["right_arm_1"] < 0.9


@pytest.mark.unit
def test_one_step_accelerations_are_what_the_post_check_averages():
    from motion_io import joint_derivatives, one_step_accelerations

    fps, frames = 100.0, 40
    dt = 1.0 / fps
    # constant accelerations: both estimates are exact inside the motion; the steps' is zero at the two ends
    acceleration = np.linspace(-20.0, 20.0, 22)
    quadratic = _stance(frames) + 0.5 * acceleration * (np.arange(frames) * dt)[:, None] ** 2
    steps = one_step_accelerations(quadratic, fps)
    np.testing.assert_allclose(
        joint_derivatives(quadratic, fps)[1], np.broadcast_to(acceleration, steps.shape), atol=1e-6
    )
    np.testing.assert_allclose(steps[1:-1], np.broadcast_to(acceleration, steps[1:-1].shape), atol=1e-6)
    assert not steps[0].any() and not steps[-1].any()

    # bang-bang steps switching every two frames
    commanded = 30.0 * np.where((np.arange(frames) // 2) % 2 == 0, 1.0, -1.0)
    commanded[[0, -1]] = 0.0
    position = np.zeros(frames)
    for k in range(1, frames - 1):
        position[k + 1] = 2.0 * position[k] - position[k - 1] + commanded[k] * dt**2
    steps = one_step_accelerations(position[:, None], fps)[:, 0]
    post_check = joint_derivatives(position[:, None], fps)[1][:, 0]
    np.testing.assert_allclose(steps[1:-1], commanded[1:-1], atol=1e-6)
    averaged = (steps[:-2] + 2.0 * steps[1:-1] + steps[2:]) / 4.0  # frames 1 .. T-2
    np.testing.assert_allclose(post_check[2:-2], averaged[1:-1], atol=1e-6)
    # the average halves these short peaks: the post-check sees 15 where the steps command 30
    assert np.abs(post_check[2:-2]).max() == pytest.approx(15.0)


@pytest.mark.unit
def test_torque_ratios_of_the_two_estimators():
    from motion_io import (
        JOINT_NAMES,
        check_motion,
        drive_parameters,
        drive_peak_torque,
        drive_torque,
        joint_derivatives,
        link_torques,
        load_floating_model,
        load_model,
        one_step_accelerations,
        torque_limit,
        torque_ratios,
    )

    fps, frames = 100.0, 60
    t = np.arange(frames) / fps
    joint_pos = _stance(frames)
    joint_pos[:, JOINT_NAMES.index("right_arm_3")] += 0.3 * np.sin(4.0 * np.pi * t)
    joint_pos[:, JOINT_NAMES.index("torso_1")] += 0.1 * np.sin(2.0 * np.pi * t)
    base_pose = np.stack([0.2 * t**2, np.zeros_like(t), 0.3 * t], axis=1)
    gear, drive = torque_ratios(fps, joint_pos, base_pose)
    assert gear.shape == drive.shape == (frames, len(JOINT_NAMES))
    # the post-check estimate is the motion check's
    report = check_motion(load_model(), fps, joint_pos, base_pose)
    for name, ratio in report["drive_torque_over_current_limit"].items():
        assert round(float(drive[:, JOINT_NAMES.index(name)].max()), 3) == ratio, name
    for name, ratio in report["torque"]["peak_over_momentary_rating"].items():
        assert round(float(gear[:, JOINT_NAMES.index(name)].max()), 3) == ratio, name
    model = load_floating_model()
    velocity, own = joint_derivatives(joint_pos, fps)
    np.testing.assert_allclose(
        link_torques(model, fps, joint_pos, base_pose, joint_acceleration=own),
        link_torques(model, fps, joint_pos, base_pose),
        rtol=0.0,
        atol=1e-9,
    )

    # the one-step estimate turns the links and the rotors with the steps' accelerations, at the motion's velocities
    steps = one_step_accelerations(joint_pos, fps)
    link = link_torques(model, fps, joint_pos, base_pose, joint_acceleration=steps)
    gear_rating = np.array([torque_limit(name) for name in JOINT_NAMES])
    drive_rating = np.array([drive_peak_torque(name) for name in JOINT_NAMES])
    expected_drive = np.abs(drive_torque(link, velocity, steps, *drive_parameters())) / drive_rating
    gear, drive = torque_ratios(fps, joint_pos, base_pose, estimator="one_step")
    np.testing.assert_allclose(gear, np.abs(link) / gear_rating, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(drive, expected_drive, rtol=0.0, atol=1e-12)
    # right_arm_3 still accelerates in the last frame, where the steps' estimate is zero: the rotor term shows
    rotor_on_own = np.abs(drive_torque(link, velocity, own, *drive_parameters())) / drive_rating
    assert abs(rotor_on_own - expected_drive)[-1, JOINT_NAMES.index("right_arm_3")] > 0.05

    # constant joint accelerations: the two estimates differ only at the ends, where the steps' is zero
    quadratic = _stance(frames) + 0.5 * np.linspace(-10.0, 10.0, 22) * t[:, None] ** 2
    post = torque_ratios(fps, quadratic, base_pose)
    steps = torque_ratios(fps, quadratic, base_pose, estimator="one_step")
    for post_ratio, step_ratio in zip(post, steps, strict=True):
        np.testing.assert_allclose(step_ratio[1:-1], post_ratio[1:-1], rtol=0.0, atol=1e-9)
        assert not np.allclose(step_ratio[[0, -1]], post_ratio[[0, -1]], rtol=0.0, atol=1e-6)
    with pytest.raises(ValueError, match="estimator"):
        torque_ratios(fps, quadratic, base_pose, estimator="peak")


def _elbow_motion(amplitude: float, fps: float = 250.0, frames: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """The dance stance with right_arm_3 swinging about -1 rad at 40 rad/s: ``amplitude`` 0.075 rad asks about
    120 rad/s^2, 1.2 of what its drive delivers at its current limit, at 0.95 of its URDF speed."""
    from motion_io import JOINT_NAMES

    t = np.arange(frames) / fps
    joint_pos = _stance(frames)
    joint_pos[:, JOINT_NAMES.index("right_arm_3")] = -1.0 + amplitude * np.sin(40.0 * t)
    return joint_pos, np.zeros((frames, 3))


@pytest.mark.unit
def test_torque_report_judges_gear_and_drive_against_their_limits():
    from motion_io import JOINT_NAMES, drive_peak_torque, torque_limit, torque_report

    fps = 100.0
    link, drive = np.zeros((200, len(JOINT_NAMES))), np.zeros((200, len(JOINT_NAMES)))
    drive[50:53, JOINT_NAMES.index("right_arm_3")] = 1.01 * drive_peak_torque("right_arm_3")
    link[120, JOINT_NAMES.index("torso_1")] = -0.9 * torque_limit("torso_1")
    report = torque_report(link, fps, drive_torque=drive)
    assert not report["within_ratings"] and not report["within_margin"]
    assert report["over_ratings"] == {"right_arm_3": {"drive": 1.01}}
    assert report["time_above_current_limit_s"] == {"right_arm_3": pytest.approx(0.03)}
    # torso_1 is inside the margin, right_arm_3 over its rating: each listed once
    assert report["over_margin"] == ["torso_1"]
    assert next(iter(report["drive_peak_over_current_limit"])) == "right_arm_3"
    assert report["margin"] == 0.15
    # the worst at 0.95: within the ratings, not within the margin
    scaled = torque_report(link, fps, drive_torque=drive * 0.95 / 1.01)
    assert scaled["within_ratings"] and not scaled["within_margin"]
    assert scaled["over_ratings"] == {} and scaled["over_margin"] == ["right_arm_3", "torso_1"]
    # without the drive torque: the gear figures only, as before the drive torque was judged
    assert list(torque_report(link, fps)) == ["peak_over_momentary_rating", "peak_n_m", "time_above_repeated_rating_s"]


@pytest.mark.unit
def test_margin_warning_leaves_a_joint_the_limiter_held():
    from motion_io import JOINT_NAMES, torque_judgement

    gear, drive = np.zeros(len(JOINT_NAMES)), np.zeros(len(JOINT_NAMES))
    # a limiter that holds left_arm_3 at its target 0.85 shows a little above it in the check
    drive[JOINT_NAMES.index("left_arm_3")] = 0.852
    held = torque_judgement(gear, drive)
    assert held["within_margin"] and held["over_margin"] == []
    drive[JOINT_NAMES.index("left_arm_3")] = 0.857
    over = torque_judgement(gear, drive)
    assert not over["within_margin"] and over["over_margin"] == ["left_arm_3"] and over["within_ratings"]


@pytest.mark.unit
def test_check_motion_passes_a_still_stance():
    from motion_io import check_motion, load_model

    report = check_motion(load_model(), 100.0, _stance(50), np.zeros((50, 3)))
    assert report["verdict"] == {"passed": True, "failed": [], "warnings": [], "not_checked": []}
    assert report["torque"]["margin"] == 0.15
    assert report["speed"] == {"within": True, "tolerance": 1.001}
    assert report["limits"]["outside_runtime_range_rad"] == {} and report["limits"]["runtime_factor"] == 0.95
    for estimate in ("post_check", "one_step"):
        # gravity alone: torso_1 carries the upper body
        assert report["torque"][estimate]["max_drive_joint"] == "torso_1", estimate
        assert report["torque"][estimate]["within_margin"], estimate


@pytest.mark.unit
def test_check_motion_fails_an_elbow_that_needs_more_than_its_drive_delivers():
    from motion_io import check_motion, load_model

    report = check_motion(load_model(), 250.0, *_elbow_motion(0.075))
    torque = report["torque"]
    assert report["verdict"]["failed"] == ["torque_ratings"] and not report["verdict"]["passed"]
    assert "drive" in torque["over_ratings"]["right_arm_3"] and "gear" not in torque["over_ratings"]["right_arm_3"]
    assert torque["post_check"]["max_drive_ratio"] == pytest.approx(1.2, abs=0.01)
    assert "right_arm_3" in torque["post_check"]["time_above_current_limit_s"]
    # its speed and its gear stay within: only the drive fails
    assert report["speed"]["within"] and report["peak_speed_ratio"]["right_arm_3"] == pytest.approx(0.951, abs=0.002)
    assert torque["post_check"]["max_gear_ratio"] < 0.86
    # the legacy figures keep their meaning and come from the same drive torque
    assert report["drive_torque_over_current_limit"] == torque["post_check"]["drive_peak_over_current_limit"]
    assert "torque_ratio_p999" in report
    # the drive figures are those of one estimate each, never beside the judgement of the worse one
    assert {"drive_peak_over_current_limit", "drive_peak_n_m", "time_above_current_limit_s"}.isdisjoint(torque)

    # smaller: inside the margin only, a warning; smaller still: passed
    warned = check_motion(load_model(), 250.0, *_elbow_motion(0.055))
    assert warned["verdict"] == {"passed": True, "failed": [], "warnings": ["torque_margin"], "not_checked": []}
    assert warned["torque"]["over_margin"] == ["right_arm_3"]
    assert check_motion(load_model(), 250.0, *_elbow_motion(0.04))["verdict"]["passed"]


@pytest.mark.unit
def test_check_motion_judges_the_torque_of_the_frame_steps_too():
    from motion_io import JOINT_NAMES, check_motion, load_model

    # one frame of the elbow 6 mrad off its path: the frame steps ask 2 x 0.006 / dt^2 = 120 rad/s^2 there, the
    # post-check estimate averages that to a quarter of it
    fps, frames = 100.0, 60
    joint_pos = _stance(frames)
    joint_pos[30, JOINT_NAMES.index("right_arm_3")] += 0.006
    report = check_motion(load_model(), fps, joint_pos, np.zeros((frames, 3)))
    torque = report["torque"]
    assert torque["post_check"]["within_ratings"] and not torque["one_step"]["within_ratings"]
    assert torque["one_step"]["over_ratings"]["right_arm_3"]["drive"] > 1.0
    # the time above the current limit is that of the estimate it was found in
    assert torque["one_step"]["time_above_current_limit_s"] == {"right_arm_3": pytest.approx(0.01)}
    assert torque["post_check"]["time_above_current_limit_s"] == {}
    assert torque["post_check"]["drive_peak_over_current_limit"]["right_arm_3"] < 1.0
    # the judgement is that of the worse estimate, and its entries name it
    assert not torque["within_ratings"]
    assert torque["over_ratings"] == {
        joint: {**ratios, "estimate": "one_step"} for joint, ratios in torque["one_step"]["over_ratings"].items()
    }
    assert report["verdict"]["failed"] == ["torque_ratings"]


@pytest.mark.unit
def test_feasibility_verdict_of_blocks_written_before_the_checks_existed():
    import json

    from motion_io import feasibility_verdict, verdict_messages

    with np.load(MOTION) as data:
        stored = json.loads(str(data["metadata"]))["feasibility"]
    # test_groove.npz predates the torque, support, speed and runtime-range figures; its speeds are judged from the
    # rounded peak ratios it has
    assert {"torque", "support", "speed"}.isdisjoint(stored)
    verdict = feasibility_verdict(stored)
    assert verdict == {"passed": False, "failed": [], "warnings": [], "not_checked": ["torque_ratings", "support"]}
    assert [line.split(":")[0] for line in verdict_messages(stored)] == [
        "not checked [torque_ratings]",
        "not checked [support]",
    ]
    # a speed above the URDF limit in an old block fails it
    fast = {**stored, "peak_speed_ratio": {**stored["peak_speed_ratio"], "right_arm_0": 1.002}}
    assert feasibility_verdict(fast)["failed"] == ["joint_speed"]


@pytest.mark.unit
def test_verdict_exit_status():
    from motion_io import verdict_exit_status

    passed = {"passed": True, "failed": [], "warnings": [], "not_checked": []}
    warned = {**passed, "warnings": ["support"]}
    failed = {**passed, "passed": False, "failed": ["torque_ratings"]}
    unchecked = {**passed, "passed": False, "not_checked": ["support"]}
    assert verdict_exit_status(passed) == verdict_exit_status(passed, strict=True) == 0
    assert verdict_exit_status(warned) == 0 and verdict_exit_status(warned, strict=True) == 1
    assert verdict_exit_status(failed) == verdict_exit_status(failed, strict=True) == 1
    assert verdict_exit_status(unchecked) == 0 and verdict_exit_status(unchecked, strict=True) == 1


@pytest.mark.unit
def test_verdict_messages_name_the_check_and_what_it_found():
    from motion_io import check_motion, feasibility_verdict, load_model, verdict_messages, verdict_summary

    report = check_motion(load_model(), 250.0, *_elbow_motion(0.075))
    report["support"].update(within_tolerance=False, min_support_margin_cm=-9.5, outside_support_s=0.7)
    report["limit_violations"] = ["left_arm_1"]
    report["min_limit_margin_rad"]["left_arm_1"] = -0.012
    report["verdict"] = feasibility_verdict(report)
    assert verdict_summary(report["verdict"]) == "failed: joint_limits, torque_ratings; warnings: support"
    lines = verdict_messages(report)
    assert [line.split(":")[0] for line in lines] == [
        "failed [joint_limits]",
        "failed [torque_ratings]",
        "warning [support]",
    ]
    assert "left_arm_1 by 0.012 rad" in lines[0]
    assert "right_arm_3 drive 1.2" in lines[1] and "(post-check estimate)" in lines[1]
    # the retargeter's support warning, word for word
    assert lines[2] == (
        "warning [support]: the reference leaves the support triangle by more than the policy is expected to"
        " recover (-9.5 cm, 0.7 s outside)."
    )


@pytest.mark.unit
def test_worse_estimate_judgement_takes_each_joints_figures_from_one_estimate():
    from motion_io import JOINT_NAMES, _worse_estimate_judgement

    zeros = np.zeros(len(JOINT_NAMES))
    post_gear, post_drive, step_gear, step_drive = zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy()
    elbow, shoulder = JOINT_NAMES.index("right_arm_3"), JOINT_NAMES.index("left_arm_0")
    # the elbow: the post-check gear over its rating, the one-step drive further over its own
    post_gear[elbow], step_drive[elbow], step_gear[elbow] = 1.05, 1.10, 0.98
    # the shoulder: inside the margin in one estimate only
    post_drive[shoulder] = 0.9
    judgement = _worse_estimate_judgement(
        {"post_check": (post_gear, post_drive), "one_step": (step_gear, step_drive)}, 0.15
    )
    assert not judgement["within_ratings"] and not judgement["within_margin"]
    assert judgement["over_ratings"] == {"right_arm_3": {"drive": 1.1, "estimate": "one_step"}}
    assert judgement["over_margin"] == ["left_arm_0"]


@pytest.mark.unit
def test_messages_keep_an_excess_that_rounds_away():
    from motion_io import check_motion, feasibility_verdict, load_model, verdict_messages

    report = check_motion(load_model(), 100.0, _stance(50), np.zeros((50, 3)))
    # figures the block rounds to 1e-4 rad and 1e-3: unrounded they were 2e-5 rad and 1.0004
    report["limit_violations"] = ["left_arm_1"]
    report["min_limit_margin_rad"]["left_arm_1"] = -0.0
    report["limits"]["outside_runtime_range_rad"] = {"right_arm_1": 0.0}
    torque = report["torque"]
    torque.update(within_ratings=False, within_margin=False, over_margin=["torso_1"])
    torque["post_check"]["over_ratings"] = {"right_arm_3": {"drive": 1.0}}
    # right_arm_3 is inside the margin in one estimate and over its rating in the other: it fails, it does not warn
    torque["one_step"]["over_margin"] = ["right_arm_3", "torso_1"]
    report["verdict"] = feasibility_verdict(report)
    lines = dict(line.split(": ", 1) for line in verdict_messages(report))
    assert lines["failed [joint_limits]"].endswith("left_arm_1 by less than 0.0001 rad.")
    assert lines["failed [torque_ratings]"].endswith("right_arm_3 drive just above 1 (post-check estimate).")
    assert lines["warning [torque_margin]"] == (
        "torque above 0.85 (+0.005) of a rating, inside the margin kept for the controller's corrections:"
        " torso_1 (one-step estimate)."
    )
    assert lines["warning [runtime_range]"].endswith("right_arm_1 by less than 0.0001 rad.")


@pytest.mark.unit
def test_read_motion_reads_any_dof_order_and_names_what_is_missing(tmp_path):
    from motion_io import BASE_DOF_NAMES, JOINT_NAMES, read_motion

    names = [*JOINT_NAMES[::-1], *BASE_DOF_NAMES]
    positions = np.random.default_rng(3).uniform(-1.0, 1.0, (4, len(names)))
    path = tmp_path / "motion.npz"
    np.savez(path, fps=np.float32(50.0), dof_names=np.array(names), dof_positions=positions.astype(np.float32))
    fps, joint_pos, base_pose, metadata = read_motion(path)
    assert fps == 50.0 and metadata == {}
    np.testing.assert_array_equal(joint_pos[:, 0], positions[:, names.index("torso_0")].astype(np.float32))
    np.testing.assert_array_equal(base_pose[:, 2], positions[:, names.index("base_yaw")].astype(np.float32))
    np.savez(path, fps=50.0, dof_names=np.array(names[1:]), dof_positions=positions[:, 1:])
    with pytest.raises(ValueError, match="head_1"):
        read_motion(path)
    np.savez(path, fps=50.0, dof_names=np.array(names), dof_positions=positions[:1])
    with pytest.raises(ValueError, match="at least 2"):
        read_motion(path)
    np.savez(path, fps=0.0, dof_names=np.array(names), dof_positions=positions)
    with pytest.raises(ValueError, match="fps"):
        read_motion(path)
    positions[2, 5] = np.nan
    np.savez(path, fps=50.0, dof_names=np.array(names), dof_positions=positions)
    with pytest.raises(ValueError, match="not finite"):
        read_motion(path)
    (tmp_path / "text.npz").write_text("no archive")
    with pytest.raises(ValueError, match="cannot be read"):
        read_motion(tmp_path / "text.npz")
    np.save(tmp_path / "array.npy", positions)
    with pytest.raises(ValueError, match="not an .npz archive"):
        read_motion(tmp_path / "array.npy")
    with pytest.raises(OSError):
        read_motion(tmp_path / "nowhere.npz")
    # metadata that is not JSON: the positions are checked all the same, without the stored check
    positions[2, 5] = 0.0
    np.savez(path, fps=50.0, dof_names=np.array(names), dof_positions=positions, metadata="{not json")
    assert read_motion(path)[3] == {}


MOTIONS_DIR = RBY1_LAB_ASSETS_DIR / "motions"


@functools.cache
def _task_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Joints and keypoints of the registered dance task (RBY1MDanceEnvCfg), the joints in its patterns' order."""
    from motion_io import JOINT_NAMES

    from isaaclab.utils.string import resolve_matching_names

    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg

    cfg = RBY1MDanceEnvCfg()
    _, joints = resolve_matching_names(cfg.actions.joints.joint_names, list(JOINT_NAMES), preserve_order=True)
    return tuple(joints), tuple(cfg.commands.motion.body_names)


def _command_limits(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Velocity and acceleration limits of the task's joint commands, resolved as the action term resolves them."""
    from isaaclab.utils.string import resolve_matching_names_values

    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg

    joints = RBY1MDanceEnvCfg().actions.joints
    limits = []
    for table in (joints.velocity_limit, joints.acceleration_limit):
        ids, _, values = resolve_matching_names_values(table, names)
        limits.append(np.array([values[ids.index(i)] for i in range(len(names))]))
    return limits[0], limits[1]


def _soft_limits(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The range the task clips targets to: the middle 95 % of the ranges the robot enforces (Isaac Lab's rule)."""
    from motion_io import joint_limits, load_model

    lower, upper, _ = joint_limits(load_model(), names)
    middle, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    return middle - 0.95 * half, middle + 0.95 * half


def _task_report(path: Path) -> list[str]:
    joints, keypoints = _task_names()
    motion = DanceMotion(path, joints, keypoints, "cpu")
    lower, upper = _soft_limits(joints)
    velocity, acceleration = _command_limits(joints)
    return reference_limit_report(joints, motion.joint_pos.numpy(), motion.dt, lower, upper, velocity, acceleration)


@pytest.mark.unit
def test_reference_report_names_joints_outside_the_range():
    joint_pos = np.zeros((100, 3))
    joint_pos[40:60, 1] = 0.53
    # float32 storage puts a frame at the limit about 1e-7 rad past it: within the position tolerance
    joint_pos[:, 2] = -0.5 - 5e-7
    lines = reference_limit_report(["torso_0", "right_arm_1", "head_0"], joint_pos, 0.01, -0.5, 0.5, np.inf, np.inf)
    assert lines == ["right_arm_1: 0.030 rad outside the range targets are clipped to, for 0.20 s"]


@pytest.mark.unit
def test_reference_report_flags_speed_and_acceleration():
    dt, t = 0.01, np.arange(200) * 0.01
    omega = 2.0 * np.pi * 2.0
    joint_pos = np.stack(
        (
            23.7 / omega**2 * np.sin(omega * t),  # 23.7 rad/s^2 against 20
            1.05 * 2.0 * t,  # 5 % over its speed limit
            1.005 * 20.0 / omega**2 * np.sin(omega * t),  # 0.5 % over its acceleration limit: inside the tolerance
            1.005 * 2.0 * t,  # 0.5 % over its speed limit: inside the tolerance
        ),
        axis=1,
    )
    lines = reference_limit_report(
        ["torso_2", "right_arm_3", "left_arm_3", "head_0"],
        joint_pos,
        dt,
        -10.0,
        10.0,
        [5.0, 2.0, 5.0, 2.0],
        [20.0, 80.0, 20.0, 80.0],
    )
    assert len(lines) == 2
    assert lines[0].startswith("torso_2: acceleration 23.6") and "1.18 times the commanded 20 rad/s^2" in lines[0]
    assert lines[1] == "right_arm_3: speed 2.10 rad/s, 1.05 times the commanded 2 rad/s"


@pytest.mark.unit
def test_crisp_v6_report_is_the_three_known_joints():
    path = MOTIONS_DIR / "upload_63-77_crisp_v6.npz"
    if not path.exists():
        pytest.skip(f"{path.name} is not in this checkout")
    # retargeted 0.05 rad inside the ranges, where the task's 95 % band is narrower (review of 2026-11-29); its rates
    # keep to the limits it was made with but for float32 storage (20.0033 and 80.0014 rad/s^2 against 20 and 80);
    # arm_3 is commanded 60 since 2026-12-09, which this motion of before goes beyond
    assert _task_report(path) == [
        "right_arm_1: 0.029 rad outside the range targets are clipped to, for 0.77 s",
        "right_arm_3: 0.016 rad outside the range targets are clipped to, for 0.33 s",
        "right_arm_3: acceleration 80.00 rad/s^2, 1.33 times the commanded 60 rad/s^2",
        "left_arm_1: 0.019 rad outside the range targets are clipped to, for 0.46 s",
        "left_arm_3: acceleration 80.00 rad/s^2, 1.33 times the commanded 60 rad/s^2",
    ]


@pytest.mark.unit
@pytest.mark.parametrize("name", ["test_groove.npz", "test_groove_stance.npz"])
def test_shipped_test_motions_report_torso_2(name):
    # written before the generator kept to the commanded accelerations; kept as they are (tests and goldens use them)
    lines = _task_report(MOTIONS_DIR / name)
    assert len(lines) == 1
    assert lines[0].startswith("torso_2: acceleration 23.56 rad/s^2, 1.18 times the commanded 20")


@pytest.mark.unit
def test_test_motion_generator_respects_the_command_accelerations():
    from make_test_motion import command_limit_excess, make_motion
    from motion_io import JOINT_NAMES

    fps = 50.0
    joint_pos, _ = make_motion(24.0, fps, 120.0, 1.0, 0.8)
    peak = dict(zip(JOINT_NAMES, np.abs(np.diff(joint_pos, 2, axis=0)).max(axis=0) * fps**2, strict=True))
    assert max(value for name, value in peak.items() if name.startswith("torso_")) <= 20.0
    assert max(value for name, value in peak.items() if not name.startswith("torso_")) <= 80.0
    # 0.12 (1 - cos) at 120 bpm: the frame steps of a cosine of 4 pi rad/s at 50 fps
    assert peak["torso_2"] == pytest.approx(0.12 * (2.0 - 2.0 * np.cos(4.0 * np.pi / fps)) * fps**2, rel=1e-3)
    assert command_limit_excess(joint_pos, fps) == []
    # a faster tempo leaves the limits, and the generator's self-check says where
    faster, _ = make_motion(24.0, fps, 140.0, 1.0, 0.8)
    assert any(entry.startswith("torso_2 acceleration") for entry in command_limit_excess(faster, fps))


@pytest.mark.unit
def test_test_motion_generator_warns_and_fails_only_with_strict(tmp_path):
    import json

    script = Path(__file__).resolve().parents[1] / "tools" / "dance" / "make_test_motion.py"
    for strict, status in ((False, 0), (True, 1)):
        output = tmp_path / f"strict_{strict}.npz"
        command = [sys.executable, str(script), "--output", str(output), "--bpm", "140", "--duration", "6"]
        result = subprocess.run(
            [*command, *(["--strict"] if strict else [])], capture_output=True, text=True, timeout=120
        )
        # the retargeter's rule: written and warned about either way, status 1 only with --strict
        assert result.returncode == status, result.stderr[-2000:]
        assert "warning [command_limits]: torso_2 acceleration 25.61 rad/s^2 > 20" in result.stderr
        with np.load(output) as data:
            metadata = json.loads(str(data["metadata"]))
        assert metadata["generator_revision"] == 2
        assert "torso_2 acceleration 25.61 rad/s^2 > 20" in metadata["command_limit_excess"]
    # the shipped test motions predate the revision and its check
    with np.load(MOTIONS_DIR / "test_groove_stance.npz") as data:
        assert "generator_revision" not in json.loads(str(data["metadata"]))


@pytest.mark.unit
def test_every_shipped_motion_passes_the_load_checks():
    joints, keypoints = _task_names()
    assert "link_head_1" in keypoints and len(joints) == 22
    paths = sorted(MOTIONS_DIR.glob("*.npz"))
    assert len(paths) >= 3
    for path in paths:
        motion = DanceMotion(path, joints, keypoints, "cpu")
        assert motion.num_frames >= 2 and motion.fps > 0.0, path.name


def _rewritten(source: Path, target: Path, **arrays) -> Path:
    """A copy of a motion file with some arrays replaced."""
    with np.load(source) as data:
        content = {key: data[key] for key in data.files}
    np.savez(target, **{**content, **arrays})
    return target


@pytest.mark.unit
def test_motion_with_one_frame_or_nan_is_refused(tmp_path):
    with np.load(MOTION) as data:
        positions, velocities, bodies = data["dof_positions"], data["dof_velocities"], data["body_positions"]
        dof_names = data["dof_names"]
    nan_positions = positions.copy()
    nan_positions[7, 3] = np.nan
    nan_bodies = bodies.copy()
    nan_bodies[5, 0, 2] = np.inf
    cases = {
        "one_frame": (
            {"dof_positions": positions[:1], "dof_velocities": velocities[:1], "body_positions": bodies[:1]},
            "'dof_positions' has 1 frame",
        ),
        "nan": (
            {"dof_positions": nan_positions},
            "'dof_positions' has 1 values that are not finite, the first at frame 7",
        ),
        "inf_body": ({"body_positions": nan_bodies}, "'body_positions' has 1 values that are not finite"),
        "short_velocities": ({"dof_velocities": velocities[:-1]}, "'dof_velocities' has the shape"),
        "body_frames": ({"body_positions": bodies[:-1]}, "'body_positions' has the shape"),
        "columns": (
            {"dof_names": np.array([*dof_names, "extra"])},
            rf"'dof_positions' has the shape \({len(positions)}, {len(dof_names)}\); its 'dof_names' need",
        ),
        "no_rate": ({"fps": np.float32(0.0)}, "'fps' is 0"),
    }
    for name, (arrays, message) in cases.items():
        path = _rewritten(MOTION, tmp_path / f"{name}.npz", **arrays)
        with pytest.raises(ValueError, match=f"{path.name}.*{message}"):
            DanceMotion(path, JOINTS, BODIES, "cpu")


def _tracking_term(motion: DanceMotion, check: str, clip: torch.Tensor | None = None):
    """The dance joint action as its start-up check sees it, built without a simulator."""
    from rby1_lab.tasks.dance.mdp.actions import ReferenceTrackingJointPositionAction

    term = ReferenceTrackingJointPositionAction.__new__(ReferenceTrackingJointPositionAction)
    term.cfg = SimpleNamespace(reference_check=check, clip=None if clip is None else {".*": (-1.0, 1.0)})
    term._clip = clip
    term._num_joints = len(motion.joint_names)
    term._joint_names = list(motion.joint_names)
    term._velocity_limit = torch.tensor([10.0])
    term._acceleration_limit = torch.tensor([20.0, 80.0, 80.0])
    # two environments: the check takes the tightest range of them
    term._limits = torch.tensor([[[-3.0, 3.0]] * 3, [[-3.0, 2.5]] * 3])
    term._command = SimpleNamespace(motion=motion)
    return term


@pytest.mark.unit
def test_reference_check_warns_refuses_or_stays_quiet_at_start(caplog):
    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg

    assert RBY1MDanceEnvCfg().actions.joints.reference_check == "warn"
    motion = DanceMotion(MOTION, ["torso_2", "right_arm_0", "head_1"], BODIES, "cpu")
    logger = "rby1_lab.tasks.dance.mdp.actions"
    with caplog.at_level(logging.WARNING, logger=logger):
        _tracking_term(motion, "warn")._check_reference()
    [record] = [r for r in caplog.records if r.name == logger]
    assert "test_groove.npz" in record.getMessage()
    assert "torso_2: acceleration 23.56 rad/s^2" in record.getMessage() and "right_arm_0" not in record.getMessage()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=logger):
        _tracking_term(motion, "off")._check_reference()
    assert not caplog.records
    with pytest.raises(ValueError, match="test_groove.npz.*torso_2: acceleration"):
        _tracking_term(motion, "error")._check_reference()
    with pytest.raises(ValueError, match="'warn', 'error' or 'off'"):
        _tracking_term(motion, "warning")._check_reference()
    # a clip narrows the range the targets keep to: right_arm_0's raise to -1.0 rad leaves it
    clip = torch.tensor([[[-0.5, 0.5]] * 3] * 2)
    with pytest.raises(ValueError, match="right_arm_0: 0.500 rad outside the range targets are clipped to"):
        _tracking_term(motion, "error", clip)._check_reference()


@pytest.mark.unit
def test_joint_action_checks_its_reference_when_built(monkeypatch, caplog):
    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg
    from rby1_lab.tasks.dance.mdp.actions import ReferenceTrackingJointPositionAction
    from rby1_lab.tasks.reach.mdp.actions import ReferenceJointPositionAction

    cfg = RBY1MDanceEnvCfg()
    joints, keypoints = _task_names()
    lower, upper = _soft_limits(list(joints))
    velocity, acceleration = _command_limits(list(joints))
    num_envs = 2

    def simulated_parent_init(self, cfg, env):
        # what the parent term reads from the simulated robot: the soft limits, the command limits, the start pose
        self.cfg, self._env = cfg, env
        self._joint_names, self._num_joints, self._clip = list(joints), len(joints), None
        self._limits = torch.tensor(np.stack((lower, upper), axis=-1), dtype=torch.float32).repeat(num_envs, 1, 1)
        self._velocity_limit = torch.tensor(velocity, dtype=torch.float32)
        self._acceleration_limit = torch.tensor(acceleration, dtype=torch.float32)
        self._ref_pos = torch.zeros(num_envs, len(joints))

    monkeypatch.setattr(ReferenceJointPositionAction, "__init__", simulated_parent_init)
    motion = DanceMotion(cfg.commands.motion.motion_file, joints, keypoints, "cpu")
    command = SimpleNamespace(joint_names=list(joints), motion=motion)
    env = SimpleNamespace(
        num_envs=num_envs, device="cpu", command_manager=SimpleNamespace(get_term={"motion": command}.__getitem__)
    )
    logger = "rby1_lab.tasks.dance.mdp.actions"
    # the registered task's default motion: one warning, at construction (the environment's start)
    with caplog.at_level(logging.WARNING, logger=logger):
        ReferenceTrackingJointPositionAction(cfg.actions.joints, env)
    [record] = [r for r in caplog.records if r.name == logger]
    assert "test_groove_stance.npz" in record.getMessage()
    assert "torso_2: acceleration 23.56 rad/s^2, 1.18 times the commanded 20 rad/s^2" in record.getMessage()
    cfg.actions.joints.reference_check = "error"
    with pytest.raises(ValueError, match="test_groove_stance.npz.*torso_2: acceleration 23.56"):
        ReferenceTrackingJointPositionAction(cfg.actions.joints, env)


M_V13_URDF = RBY1_LAB_ASSETS_DIR / "robots" / "rby1" / "urdf" / "rby1_m_v1.3.urdf"


@pytest.mark.unit
def test_drive_lookups_take_the_tables_of_the_urdfs_hardware_version():
    import motion_io
    from motion_io import DEFAULT_URDF, JOINT_NAMES, drive_parameters, drive_peak_torque, repeated_peak_torque

    from rby1_lab.assets import rby1_drive_data, rby1_models

    assert motion_io.drive_tables() is motion_io.drive_tables(DEFAULT_URDF) is rby1_models.M_V12.drive
    assert motion_io.drive_tables(M_V13_URDF) is rby1_models.M_V13.drive
    # without a URDF every lookup is Model M v1.2's, as before the versions were told apart
    assert drive_parameters.__defaults__ == (JOINT_NAMES,)
    for old, new in zip(drive_parameters(), drive_parameters(urdf=DEFAULT_URDF), strict=True):
        np.testing.assert_array_equal(old, new)
    v12, v13 = drive_parameters(), drive_parameters(urdf=M_V13_URDF)
    wrist = np.array([rby1_drive_data.drive_group(name).startswith("arm_wrist") for name in JOINT_NAMES])
    for old, new in zip(v12, v13, strict=True):
        np.testing.assert_array_equal(old[~wrist], new[~wrist])
    roll, pitch = JOINT_NAMES.index("right_arm_6"), JOINT_NAMES.index("right_arm_5")
    assert [float(table[roll]) for table in v12] == [0.150, 1.99, 1.55]
    assert (
        [float(table[roll]) for table in v13] == [float(table[pitch]) for table in v12] == [0.118914, 1.63119, 3.46067]
    )
    assert (drive_peak_torque("left_arm_6"), drive_peak_torque("left_arm_6", M_V13_URDF)) == (33.1, 38.5)
    assert (repeated_peak_torque("left_arm_5"), repeated_peak_torque("left_arm_5", M_V13_URDF)) == (19.0, None)
    assert repeated_peak_torque("left_arm_3", M_V13_URDF) == repeated_peak_torque("left_arm_3") == 28.0


@pytest.mark.unit
def test_torque_report_names_the_joints_without_a_repeated_rating():
    from motion_io import JOINT_NAMES, torque_limit, torque_report

    fps = 100.0
    torque = np.zeros((200, len(JOINT_NAMES)))
    wrist, elbow = JOINT_NAMES.index("right_arm_5"), JOINT_NAMES.index("right_arm_3")
    torque[:30, wrist] = torque_limit("right_arm_5", M_V13_URDF)  # at the v1.3 gear limit of 10 N*m
    torque[:30, elbow] = 29.0  # above the elbow's repeated rating of 28 N*m, which both versions share
    report = torque_report(torque, fps, M_V13_URDF)
    assert report["peak_over_momentary_rating"]["right_arm_5"] == pytest.approx(1.0)
    assert report["time_above_repeated_rating_s"] == {"right_arm_3": pytest.approx(0.3)}
    assert report["repeated_rating_unknown"] == [name for name in JOINT_NAMES if name[-1] in "456" and "_arm_" in name]
    # Model M v1.2 has a rating for every joint: its report keeps its keys
    torque[:30, wrist] = 20.0
    v12 = torque_report(torque, fps)
    assert list(v12) == ["peak_over_momentary_rating", "peak_n_m", "time_above_repeated_rating_s"]
    assert v12["time_above_repeated_rating_s"] == {"right_arm_5": pytest.approx(0.3), "right_arm_3": pytest.approx(0.3)}


@pytest.mark.unit
def test_motion_check_judges_a_v13_motion_against_the_v13_wrist():
    from motion_io import DANCE_STANCE, JOINT_NAMES, check_motion, load_model, torque_ratios

    fps, frames = 50.0, 100
    stance = np.array([DANCE_STANCE.get(name, 0.0) for name in JOINT_NAMES])
    joint_pos = np.tile(stance, (frames, 1))
    roll = JOINT_NAMES.index("right_arm_6")
    joint_pos[:, roll] = 0.4 * np.sin(2.0 * np.pi * 2.0 * np.arange(frames) / fps)
    base_pose = np.zeros((frames, 3))
    model = load_model(M_V13_URDF)
    report = check_motion(model, fps, joint_pos, base_pose, M_V13_URDF)
    assert report["limit_violations"] == []
    assert report["torque"]["repeated_rating_unknown"][-1] == "left_arm_6"
    # the roll's drive ratio is its drive torque over the stand-in 38.5 N*m, not over the v1.2 roll drive's 33.1
    _, drive = torque_ratios(fps, joint_pos, base_pose, M_V13_URDF)
    _, drive_as_v12 = torque_ratios(fps, joint_pos, base_pose)
    assert drive[:, roll].max() > 0.05 and not np.allclose(drive[:, roll], drive_as_v12[:, roll])
    assert report["torque"]["post_check"]["max_drive_ratio"] == pytest.approx(float(drive.max()), abs=1e-3)


@pytest.mark.unit
def test_written_motion_records_the_model_it_was_made_for(tmp_path, monkeypatch):
    import hashlib
    import importlib.util
    import json

    from motion_io import DEFAULT_URDF, write_motion

    from rby1_lab.assets import rby1_models

    records = {}
    for urdf in (DEFAULT_URDF, M_V13_URDF):
        path = tmp_path / f"{urdf.stem}.npz"
        # a caller's own entry of that name does not stand: the writer knows which URDF it checked the motion with
        write_motion(path, 100.0, _stance(5), np.zeros((5, 3)), {"source": "test", "robot_model": "mine"}, urdf=urdf)
        with np.load(path) as data:
            metadata = json.loads(str(data["metadata"]))
        records[urdf.name] = metadata["robot_model"]
        assert metadata["robot_model"] == {
            "key": rby1_models.model_for_urdf(urdf).key,
            "version": rby1_models.model_for_urdf(urdf).version,
            "urdf": urdf.name,
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        }
        assert rby1_models.motion_model(metadata) is rby1_models.model_for_urdf(urdf)
    assert [record["key"] for record in records.values()] == ["m_v1.2", "m_v1.3"]
    # a motion written before the versions were told apart names none: it is Model M v1.2's
    assert rby1_models.motion_model({"source": "old"}) is rby1_models.M_V12
    for record in ({"key": "m_v9"}, "m_v1.3", {}):
        with pytest.raises(ValueError, match="registered: m_v1.2, m_v1.3"):
            rby1_models.motion_model({"robot_model": record})

    # the render tool shows the hardware version the motion names
    spec = importlib.util.spec_from_file_location(
        "_render_motion", Path(__file__).parents[1] / "tools/dance/render_motion.py"
    )
    render = importlib.util.module_from_spec(spec)
    pytest.importorskip("mujoco")
    pytest.importorskip("imageio")
    spec.loader.exec_module(render)
    monkeypatch.delenv(render.SDK_DIR_VARIABLE, raising=False)
    assert render.model_of_motion({}) == render.DEFAULT_MODEL
    assert render.model_of_motion({"robot_model": records["rby1_m_v1.2.urdf"]}) == render.DEFAULT_MODEL
    assert render.model_of_motion({"robot_model": records["rby1_m_v1.3.urdf"]}).name == "model_v1.3.xml"
    assert set(render.MODEL_FILES) == set(rby1_models.MODELS)
    with pytest.raises(ValueError, match="--model"):
        render.model_of_motion({"robot_model": {"key": "m_v9"}})
    # the models come from the rby1-sdk checkout the environment names: the tool is not tied to one PC
    monkeypatch.setenv(render.SDK_DIR_VARIABLE, str(tmp_path / "rby1-sdk"))
    in_checkout = tmp_path / "rby1-sdk/models/rby1m/mujoco"
    assert render.model_of_motion({}) == in_checkout / "model_v1.2.xml"
    assert render.model_of_motion({"robot_model": records["rby1_m_v1.3.urdf"]}) == in_checkout / "model_v1.3.xml"
