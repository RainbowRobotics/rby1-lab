# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance task's motion loader and the retargeting helpers, without a simulator."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR
from rby1_lab.tasks.dance.mdp.motion import BASE_DOF_NAMES, DanceMotion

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
def test_models_keep_to_the_ranges_the_robot_core_enforces():
    from xml.etree import ElementTree

    from motion_io import DEFAULT_URDF, core_joint_limits, load_model

    core = core_joint_limits()
    urdf = {
        joint.get("name"): (float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper")))
        for joint in ElementTree.parse(DEFAULT_URDF).getroot().findall("joint")
        if joint.get("type") == "revolute"
    }
    model = load_model()
    assert core, "the reference URDF is wider than the core somewhere"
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
    assert check_motion(model, 100.0, *still, copy)["limits"] == {"core_limits_applied": False}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert core_limits_listed()
        assert check_motion(load_model(), 100.0, *still)["limits"] == {"core_limits_applied": True}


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
