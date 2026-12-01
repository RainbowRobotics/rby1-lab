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
    # windows away from the ends, where the finite differences are one-sided
    np.testing.assert_allclose(zmp[5:-5], np.broadcast_to(expected, zmp[5:-5].shape), atol=1e-4)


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
        joint.get("name"): float(joint.find("limit").get("upper"))
        for joint in ElementTree.parse(DEFAULT_URDF).getroot().findall("joint")
        if joint.get("type") == "revolute"
    }
    model = load_model()
    assert core, "the reference URDF is wider than the core somewhere"
    for name, (_, upper) in core.items():
        assert upper < urdf[name]
        assert model.upperPositionLimit[model.joints[model.getJointId(name)].idx_q] == pytest.approx(upper)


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
    np.testing.assert_allclose(torques[5:-5], np.broadcast_to(expected, torques[5:-5].shape), atol=1e-3)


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
def test_drive_tables_match_the_dance_actuators():
    from motion_io import DRIVE_FRICTION, DRIVE_ROTOR_INERTIA, JOINT_NAMES, joint_value

    from rby1_lab.assets.robots.rby1 import _DANCE_ACTUATORS

    for name in JOINT_NAMES:
        cfg = next(
            c for c in _DANCE_ACTUATORS.values() if any(__import__("re").fullmatch(e, name) for e in c.joint_names_expr)
        )
        assert joint_value(DRIVE_ROTOR_INERTIA, name) == pytest.approx(cfg.armature), name
        assert joint_value(DRIVE_FRICTION, name) == pytest.approx((cfg.friction, cfg.viscous_friction)), name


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
