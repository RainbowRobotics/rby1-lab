# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Retarget a dancer's keypoints (from GEM-X, see ``rby1_dance_gemx/export_keypoints.py``) to the RB-Y1.

The base follows the dancer's pelvis on the floor: its path and heading, relative to the first frame,
become the planar base motion. The upper body is solved frame by frame with differential inverse
kinematics (pink + Pinocchio) at the output rate, with the joint position limits shrunk by a margin (the larger of
``--limit-margin`` and ``--range-margin-fraction`` of the range) and the URDF velocity limits scaled down, so the
result respects them while keeping the timing:

* ``link_torso_5`` takes the orientation of the dancer's chest (relative to the pelvis heading) and its
  height change, which the robot makes by bending its torso;
* elbows and wrists go where the dancer's arm segments point, measured in the chest frame and scaled
  to the robot's segment lengths, from the robot's own shoulders. The shoulder roll is kept below
  ``--shoulder-roll-limit`` so that the shoulder does not turn over. The arms follow faster than the body
  (``--arm-task-gain``, ``--arm-smoothing``) so that the hits of the dance stay sharp, and by the arm joints
  alone (``--arm-joints-only``): a torso that chases the wrists pays for it in torso torque and balance;
* ``link_head_2`` takes the orientation of the dancer's head;
* a weak posture task keeps the solution near the dance stance (chest 25 cm ahead of the base center, which
  puts the center of mass 6 cm ahead of it, further from the slanted edges of the support triangle) where the
  dance does not constrain it;
* ``link_torso_3`` (the robot's hip height) moves sideways with the dancer's hip sway (pelvis against the middle of
  the feet) times ``--hip-sway-gain``: torso_0 leans the lower torso, the chest task keeps the chest upright;
* the same link takes the dancer's pelvis roll and pitch (``--hip-roll-gain``, ``--hip-pitch-gain``): roll comes
  from torso_0 together with the sway (the robot couples them the way dancers do), pitch from torso_1 and torso_2;
* the wrists: the gripper points where the dancer's hand points relative to her forearm (``--hand-cost``), turned by
  arm_4/5/6 only; ``--wrist-posture-cost`` holds those joints near the stance otherwise (the wrist targets are the
  wrist centers, which they do not move). The wrist is z-y-z (v1.2): arm_6 turns the gripper about its own
  pointing axis, so the direction comes from arm_4 and arm_5 and arm_6 is left to the posture. The forearm frame the
  hand is measured in keeps still while her arm is straight (``--min-elbow-flexion``): the elbow plane of a straight
  arm spins, and arm_4 with it.
  ``--hand-frame joint`` takes the body model's forearm joint frame instead, which is defined there;
* the base follows the dancer's path without turning (``--base-yaw fixed``, default); torso_5 turns the chest
  where the dancer faces, up to ``--max-twist`` (``--base-yaw follow`` turns the base with the pelvis instead);
* a self-collision barrier on the URDF's capsules (the shapes of the robot's own check) keeps arms and
  head ``--min-distance`` away from the rest of the robot; tracking gives way where they would meet.

.. code-block:: bash

    uv run python tools/dance/retarget_dance.py --keypoints ../rby1_dance_gemx/keypoints/<clip>.npz \
        --output src/rby1_lab/assets/data/motions/<clip>.npz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pink
import pinocchio as pin
from pink.barriers import SelfCollisionBarrier
from pink.limits import ConfigurationLimit, Limit, VelocityLimit
from pink.tasks import ComTask, FrameTask, LowAccelerationTask, PostureTask
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))

from collision_model import build_collision_model  # noqa: E402

# limit_base_path and DANCE_STANCE live in motion_io (shared with make_test_motion); imported by name here, so
# retarget_dance.limit_base_path and retarget_dance.DANCE_STANCE keep working
from motion_io import (  # noqa: E402
    COM_TARGET_X,
    DANCE_STANCE,
    DEFAULT_URDF,
    GRAVITY,
    JOINT_NAMES,
    JOINT_RANGE_MARGIN_FRACTION,
    MECANUM_LX_LY,
    MECANUM_RADIUS,
    REFERENCE_BASE_ACCELERATION,
    REFERENCE_BASE_VELOCITY,
    WHEEL_SPEED_LIMIT,
    base_inertial,
    drive_parameters,
    drive_peak_torque,
    drive_torque,
    joint_range_margins,
    limit_base_path,
    load_model,
    torque_limit,
    verdict_exit_status,
    verdict_messages,
    write_motion,
)

SIDES = {"right": "Right", "left": "Left"}


CAMERA_FACING_YAW = 0.5 * np.pi
"""Heading of a dancer who faces the camera, in the keypoint frame (rby1_dance_gemx/export_keypoints.py: x' = x_gem,
y' = -z_gem; the static GEM-X camera looks along +z_gem, so facing it is +y')."""


def anatomical_frame(up: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Rotation (..., 3, 3) with columns forward, left, up from approximate up and left vectors."""
    up = up / np.linalg.norm(up, axis=-1, keepdims=True)
    forward = np.cross(left, up)
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    left = np.cross(up, forward)
    return np.stack([forward, left, up], axis=-1)


def rot_z(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.zeros((*np.shape(yaw), 3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1], out[..., 2, 2] = c, -s, s, c, 1.0
    return out


def _held_smoothed(
    times: np.ndarray, values: np.ndarray, fps: float, rate: float, smoothing: float, settle: float
) -> np.ndarray:
    """A track sampled at ``times``, its last frame held for ``settle`` [s], smoothed and resampled to ``rate``."""
    hold = int(round(settle * fps))
    if hold > 0:
        times = np.concatenate([times, times[-1] + np.arange(1, hold + 1) / fps])
        values = np.concatenate([values, np.repeat(values[-1:], hold, axis=0)])
    if smoothing > 0:
        values = gaussian_filter1d(values, smoothing * fps, axis=0, mode="nearest")
    return CubicSpline(times, values, axis=0)(np.arange(0.0, times[-1] + 1e-9, 1.0 / rate))


def load_keypoints(path: Path, rate: float, smoothing: float, settle: float = 0.0):
    """Joint positions resampled to ``rate`` (T, 77, 3), names, and metadata.

    ``settle`` [s] holds the last frame that long after the clip, before the smoothing, so that the motion
    made from it comes to rest.
    """
    with np.load(path, allow_pickle=False) as data:
        times = data["times"].astype(np.float64)
        positions = data["positions"].astype(np.float64)
        names = [str(n) for n in data["joint_names"]]
        metadata = json.loads(str(data["metadata"]))
    return _held_smoothed(times, positions, metadata["fps"], rate, smoothing, settle), names, metadata


def hand_in_forearm_joint_frame(
    path: Path, rate: float, smoothing: float, settle: float = 0.0
) -> tuple[dict[str, np.ndarray], dict[str, float]] | None:
    """The dancer's hand (wrist to middle knuckle) in a frame fixed to her forearm joint, per robot side ``(T, 3)``.

    The frame is the body model's forearm joint frame, turned by a constant so that its axes are those of
    :func:`limb_frame`: the forearm, the elbow plane's normal and their cross product. The constant is taken
    where the elbow is bent more than 40 degrees and the plane is well defined. The joint frame stays defined
    when the arm straightens, where the plane taken from the keypoints spins. Also returns how far the plane's
    normal strays from the constant in the bent frames [deg, mean]. ``None`` if the file has no joint
    rotations.
    """
    with np.load(path, allow_pickle=False) as data:
        if "rotations" not in data.files:
            return None
        times = data["times"].astype(np.float64)
        positions = data["positions"].astype(np.float64)
        rotations = data["rotations"].astype(np.float64)
        index = {str(n): i for i, n in enumerate(data["joint_names"])}
        fps = json.loads(str(data["metadata"]))["fps"]

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    directions, spread = {}, {}
    for side, human in SIDES.items():
        arm, fore, hand, knuckle = (
            positions[:, index[f"{human}{name}"]] for name in ("Arm", "ForeArm", "Hand", "HandMiddle1")
        )
        frame = rotations[:, index[f"{human}ForeArm"]]
        forearm = unit(hand - fore)
        normal = np.cross(unit(fore - arm), forearm)
        sine = np.linalg.norm(normal, axis=1)
        bent = sine > math.sin(math.radians(40.0))
        if np.count_nonzero(bent) < 5:  # hardly ever bent: the frames that are bent the most
            bent = sine >= np.sort(sine)[-min(5, len(sine))]
        local_axis = unit(np.einsum("tji,tj->ti", frame, forearm).mean(axis=0))
        local_normals = np.einsum("tji,tj->ti", frame[bent], unit(normal[bent]))
        local_normal = local_normals.mean(axis=0)
        local_normal = unit(local_normal - (local_normal @ local_axis) * local_axis)
        spread[side] = round(
            float(np.degrees(np.arccos(np.clip(unit(local_normals) @ local_normal, -1.0, 1.0))).mean()), 1
        )
        align = np.stack([local_axis, local_normal, np.cross(local_axis, local_normal)], axis=1)
        local = np.einsum("tji,tj->ti", frame @ align, knuckle - hand)
        directions[side] = _held_smoothed(times, local, fps, rate, smoothing, settle)
    return directions, spread


class JointMotionLimit(Limit):
    """Position, velocity and acceleration limits of the joints as one box on the IK step.

    The velocity toward a position limit is bounded by the speed from which the joint can still stop
    before it, ``sqrt(2 a d)``, and the velocity change per step by ``a dt``. Where the two disagree (the
    joint is already too fast toward its limit) braking wins, so the box is never empty.
    """

    def __init__(self, model: pin.Model, ids: list[int], acceleration: np.ndarray, braking: np.ndarray):
        self.v_index = np.array([model.joints[i].idx_v for i in ids])
        self.q_index = np.array([model.joints[i].idx_q for i in ids])
        self.lower = model.lowerPositionLimit[self.q_index].copy()
        self.upper = model.upperPositionLimit[self.q_index].copy()
        self.velocity = model.velocityLimit[self.v_index].copy()
        self.acceleration = acceleration[self.v_index]
        self.braking = braking[self.v_index]
        self.nv = model.nv
        self.v_prev = np.zeros(model.nv)

    def compute_qp_inequalities(self, q: np.ndarray, dt: float):
        a, v_prev = self.acceleration, self.v_prev[self.v_index]
        room_up = np.maximum(self.upper - q[self.q_index], 0.0)
        room_down = np.maximum(q[self.q_index] - self.lower, 0.0)
        b = self.braking
        high = np.minimum(np.minimum(self.velocity, np.sqrt(2.0 * b * room_up)), room_up / dt)
        low = -np.minimum(np.minimum(self.velocity, np.sqrt(2.0 * b * room_down)), room_down / dt)
        high = np.minimum(high, v_prev + a * dt)
        low = np.maximum(low, v_prev - a * dt)
        low = np.minimum(low, high)  # braking wins over the acceleration bound
        selector = np.zeros((len(self.v_index), self.nv))
        selector[np.arange(len(self.v_index)), self.v_index] = 1.0
        return np.vstack([selector, -selector]), np.concatenate([high * dt, -low * dt])


class JointTorqueLimit(Limit):
    """Joint torques of the next IK step within what the gears and the drives allow, as linear inequalities.

    The torque of a step is ``M(q) (v - v_prev) / dt + h``; ``h`` holds gravity, the base's acceleration (gravity
    tilted against it) and the velocity terms, so the torque is linear in the step. Two bounds apply per joint, each
    ``1 - margin`` of its limit:

    * the gear passes on at most its momentary peak torque (the URDF effort): the link torque;
    * the drive delivers at most its current-limit torque, which also turns the rotor and overcomes friction:
      the link torque plus rotor inertia times acceleration plus friction.

    The torques at constant velocity (gravity, base, velocity terms) are exact; their change over the step counts
    each joint's own acceleration only (the diagonal of the mass matrix).

    Whichever is lower binds; on arm_3 and torso_3-5 that is the drive. The margin is what the controller keeps to
    correct errors: a drive held at its current limit falls behind and then overshoots (robot 1.60, 2026-11-24).
    """

    def __init__(self, model: pin.Model, ids: list[int], names: list[str], margin: float):
        # an own copy: its gravity is tilted with the base's acceleration
        self.model = pin.Model(model)
        self.data = self.model.createData()
        self.v_index = np.array([model.joints[i].idx_v for i in ids])
        scale = 1.0 - margin
        self.gear = scale * np.array([torque_limit(name) for name in names])
        self.drive = scale * np.array([drive_peak_torque(name) for name in names])
        # looked up once: an IK step only evaluates motion_io's drive formula, the one the motion checks use
        self.rotor, self.coulomb, self.viscous = drive_parameters(names)
        self.nv = model.nv
        self.v_prev = np.zeros(model.nv)
        self.base_acceleration = np.zeros(2)
        """Linear acceleration of the base in its own frame [m/s^2]; set before each step."""

    def torques(self, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Link and drive torques of the limited joints for a state and an acceleration."""
        self.model.gravity.linear = np.array([-self.base_acceleration[0], -self.base_acceleration[1], -GRAVITY])
        link = pin.rnea(self.model, self.data, q, v, a)[self.v_index]
        drive = drive_torque(link, v[self.v_index], a[self.v_index], self.rotor, self.coulomb, self.viscous)
        return link, drive

    def compute_qp_inequalities(self, q: np.ndarray, dt: float):
        self.model.gravity.linear = np.array([-self.base_acceleration[0], -self.base_acceleration[1], -GRAVITY])
        mass = pin.crba(self.model, self.data, q)
        mass = np.triu(mass) + np.triu(mass, 1).T
        # torques if the joints keep their velocity (step dq = v_prev dt), and how the step changes them:
        # a = (dq / dt - v_prev) / dt
        link_keep, drive_keep = self.torques(q, self.v_prev, np.zeros(self.nv))
        # each joint's torque changes with its own acceleration only: with the coupling of the mass matrix the
        # solver lowered the elbows' torque by swinging the torso (torso_2 up to 33 deg off the dance)
        rows = np.zeros((len(self.v_index), self.nv))
        rows[np.arange(len(self.v_index)), self.v_index] = mass[self.v_index, self.v_index] / dt**2
        drive_rows = rows.copy()
        drive_rows[np.arange(len(self.v_index)), self.v_index] += self.rotor / dt**2
        keep = self.v_prev * dt
        # a bound a joint already exceeds at constant velocity moves out to that torque, so the step may still brake
        g_high = np.maximum(self.gear, link_keep) - link_keep + rows @ keep
        g_low = np.maximum(self.gear, -link_keep) + link_keep - rows @ keep
        d_high = np.maximum(self.drive, drive_keep) - drive_keep + drive_rows @ keep
        d_low = np.maximum(self.drive, -drive_keep) + drive_keep - drive_rows @ keep
        G = np.vstack([rows, -rows, drive_rows, -drive_rows]) * dt**2
        h = np.concatenate([g_high, g_low, d_high, d_low]) * dt**2
        return G, h


def limb_frame(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    """Rotation with columns along the forearm, the elbow plane's normal, and their cross product."""
    forearm = wrist - elbow
    forearm = forearm / max(np.linalg.norm(forearm), 1e-9)
    normal = np.cross(elbow - shoulder, forearm)
    if np.linalg.norm(normal) < 1e-6:  # straight arm: any normal
        normal = np.cross(forearm, [0.0, 0.0, 1.0] if abs(forearm[2]) < 0.9 else [1.0, 0.0, 0.0])
    normal = normal / np.linalg.norm(normal)
    return np.stack([forearm, normal, np.cross(forearm, normal)], axis=1)


def continuous_forearm_frames(
    shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray, min_flexion: float
) -> np.ndarray:
    """Forearm frames ``(T, 3, 3)`` like :func:`limb_frame`, kept steady while the arm is straight.

    The elbow plane of a straight arm is undefined: its normal, taken from the keypoints, spins by whole turns
    while the hand does not move, and a hand direction measured against it spins with it. Where the elbow is bent
    less than ``min_flexion`` [rad] the normal of the last bent frame is carried along instead (turned the least
    to stay across the forearm), and the turn that is left when the arm bends again is spread over the straight
    phase.
    """
    upper = elbow - shoulder
    upper = upper / np.maximum(np.linalg.norm(upper, axis=1, keepdims=True), 1e-9)
    forearm = wrist - elbow
    forearm = forearm / np.maximum(np.linalg.norm(forearm, axis=1, keepdims=True), 1e-9)
    normal = np.cross(upper, forearm)
    sine = np.linalg.norm(normal, axis=1)
    normal = normal / np.maximum(sine, 1e-9)[:, None]

    def carried(previous: np.ndarray, axis: np.ndarray) -> np.ndarray:
        across = previous - (previous @ axis) * axis
        return across / max(np.linalg.norm(across), 1e-9)

    bent = np.flatnonzero(sine > math.sin(min_flexion))
    if len(bent) == 0:  # never bent: start from the frame that is bent the most
        bent = np.array([int(np.argmax(sine))])
    for k in range(bent[0] - 1, -1, -1):
        normal[k] = carried(normal[k + 1], forearm[k])
    for start, end in zip(bent[:-1], bent[1:], strict=True):
        if end - start < 2:
            continue
        steps = [normal[start]]
        for k in range(start + 1, end + 1):
            steps.append(carried(steps[-1], forearm[k]))
        # what the carried normal is off by when the arm bends again, about the forearm, the short way round
        turn = math.atan2(np.cross(steps[-1], normal[end]) @ forearm[end], steps[-1] @ normal[end])
        for i, k in enumerate(range(start + 1, end), start=1):
            x = i / (end - start)
            normal[k] = pin.exp3(forearm[k] * turn * x * x * (3.0 - 2.0 * x)) @ steps[i]
    for k in range(bent[-1] + 1, len(normal)):
        normal[k] = carried(normal[k - 1], forearm[k])
    return np.stack([forearm, normal, np.cross(forearm, normal)], axis=2)


def point_frame(configuration, frame_name: str, direction: np.ndarray) -> np.ndarray:
    """Rotation of a frame turned the least so that its -z axis points along ``direction`` (world)."""
    rotation = configuration.get_transform_frame_to_world(frame_name).rotation
    current = -rotation[:, 2]
    target = direction / max(np.linalg.norm(direction), 1e-9)
    axis = np.cross(current, target)
    sin, cos = np.linalg.norm(axis), float(current @ target)
    if sin < 1e-9:
        return rotation
    return pin.exp3(axis / sin * math.atan2(sin, cos)) @ rotation


class JointsOnlyFrameTask(FrameTask):
    """Frame task that only the joints with velocity indices ``columns`` may serve (the others see a zero Jacobian)."""

    def __init__(self, frame: str, columns: list[int], **kwargs):
        super().__init__(frame, **kwargs)
        self.columns = np.asarray(columns)

    def compute_jacobian(self, configuration):
        jacobian = super().compute_jacobian(configuration)
        masked = np.zeros_like(jacobian)
        masked[:, self.columns] = jacobian[:, self.columns]
        return masked


class JointPostureTask(PostureTask):
    """Posture task on a subset of the joints (velocity indices ``rows``)."""

    def __init__(self, rows: list[int], cost: float, gain: float = 1.0):
        super().__init__(cost=cost, gain=gain)
        self.rows = np.asarray(rows)

    def compute_error(self, configuration):
        return super().compute_error(configuration)[self.rows]

    def compute_jacobian(self, configuration):
        return super().compute_jacobian(configuration)[self.rows]


def reduced_model(urdf: Path) -> tuple[pin.Model, pin.Model]:
    """Full model and the model of the 22 upper-body joints (everything else locked at zero)."""
    full = load_model(urdf)
    keep = set(JOINT_NAMES)
    lock = [full.getJointId(full.names[i]) for i in range(1, full.njoints) if full.names[i] not in keep]
    model = pin.buildReducedModel(full, lock, pin.neutral(full))
    return full, model


def build_parser() -> argparse.ArgumentParser:
    """The command-line options of the retargeter, with their defaults."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--rate", type=float, default=100.0, help="Output rate [Hz].")
    parser.add_argument("--smoothing", type=float, default=0.08, help="Gaussian smoothing of the keypoints [s].")
    parser.add_argument(
        "--settle-time",
        type=float,
        default=1.0,
        help="Time the dancer's last pose is held after the clip [s]: the motion ends at rest instead of in"
        " mid-movement. A policy trained on a motion that ends moving lets the base run off in the last second"
        " (nothing after the end makes it pay for that).",
    )
    parser.add_argument("--path-scale", type=float, default=1.0, help="Scale of the base path [-].")
    parser.add_argument(
        "--limit-margin",
        type=float,
        default=0.05,
        help="Smallest margin kept inside each joint's position limits [rad]; --range-margin-fraction widens it on"
        " joints with a wide range.",
    )
    parser.add_argument(
        "--range-margin-fraction",
        type=float,
        default=JOINT_RANGE_MARGIN_FRACTION,
        help="Fraction of each joint's range kept free at both of its ends where that is more than --limit-margin"
        " [-]. The dance task and the runtime clamp joint targets to the middle 95 %% of the range; the default,"
        " %(default)s (motion_io.JOINT_RANGE_MARGIN_FRACTION), keeps the reference inside it. 0 keeps"
        " --limit-margin alone, as the motions made before 2026-12 did.",
    )
    parser.add_argument(
        "--velocity-scale",
        type=float,
        default=1.0,
        help="Fraction of the URDF velocity limits of the arms (the torso has --torso-velocity-scale, the head"
        " --head-velocity). The dance commands the arms with the URDF limits and torso and head with 0.9 of them"
        " (dance_env_cfg.VELOCITY_LIMIT), above the torso's 0.85 of them (--torso-velocity-scale) and the head's"
        " 1.0 rad/s (--head-velocity) used here.",
    )
    parser.add_argument(
        "--height-gain", type=float, default=0.6, help="Chest height change of the robot per meter of the dancer's."
    )
    parser.add_argument(
        "--acceleration",
        type=float,
        nargs=3,
        default=(20.0, 80.0, 80.0),
        metavar=("TORSO", "ARM", "HEAD"),
        help="Joint acceleration limits of the result [rad/s^2]; the same values the robot controller is commanded"
        " with (training env, playback bundle). Below about 20/40 they conflict with the collision barrier on fast"
        " motions (the IK then drops the barrier for that step; the URDF's 5/10 does on this choreography), and"
        " with the sharp arms of --arm-task-gain 0.1 the arms need 80.",
    )
    parser.add_argument(
        "--torque-limit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep each joint's torque within what its gear (momentary peak, URDF effort) and its drive (current"
        " limit, with rotor and friction) allow, whichever is lower (motion_io.DRIVE_PEAK_TORQUE).",
    )
    parser.add_argument(
        "--torque-margin",
        type=float,
        # the limiter's knob starts at the check's acceptance margin, motion_io.TORQUE_MARGIN (a test ties the two)
        default=0.15,
        help="Fraction of the torque limits kept free for the controller's corrections [-]. The written motion is"
        " judged with motion_io.TORQUE_MARGIN, whatever this is.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 when the written motion fails a check (joint ranges, URDF speeds, gear and drive"
        " torque ratings) or warns (torque margin, support, the 95 %% range the task and runtime clamp to, core"
        " ranges); the motion is written either way and the checks are printed (motion_io.feasibility_verdict).",
    )
    parser.add_argument(
        "--barrier-gain",
        type=float,
        default=20.0,
        help="Gain of the collision barrier [1/s]: links approach the minimum distance at most this fast per meter"
        " of margin; low values start braking farther away, which tight acceleration limits need.",
    )
    parser.add_argument(
        "--wrist-posture-cost",
        type=float,
        default=0.2,
        help="Weight holding arm_4, 5 and 6 at the dance stance; the wrist targets do not constrain them.",
    )
    parser.add_argument(
        "--hand-cost",
        type=float,
        default=2.0,
        help="Weight of the dancer's wrist bend: the gripper turns, by the wrist joints only, to point where her hand"
        " points relative to her forearm (wrist to middle knuckle); 0 keeps the wrists at the dance stance.",
    )
    parser.add_argument(
        "--hand-smoothing",
        type=float,
        default=0.08,
        help="--smoothing of the keypoints the hand direction comes from [s]. The wrist-to-knuckle segment is 3 cm"
        " long: keypoint noise turns it by tens of degrees.",
    )
    parser.add_argument(
        "--hand-frame",
        choices=("elbow-plane", "joint"),
        default="elbow-plane",
        help="What the hand direction is measured against: the plane of shoulder, elbow and wrist taken from the"
        " keypoints, or the body model's forearm joint frame (needs joint rotations in the keypoint file, see"
        " export_keypoints.py; without them the elbow plane is used). On the 63-75 clip the joint frame moves the"
        " wrists a third less but points the gripper no closer to the dancer's hand (38 against 37 degrees).",
    )
    parser.add_argument(
        "--min-elbow-flexion",
        type=float,
        default=0.35,
        help="--hand-frame elbow-plane: elbow bend [rad] below which the dancer's arm counts as straight; its"
        " elbow plane is not used as the reference of the hand direction there (see continuous_forearm_frames).",
    )
    parser.add_argument(
        "--shoulder-roll-limit",
        type=float,
        default=1.4,
        help="Largest shoulder roll (arm_1) of the result [rad]. At 90 degrees the upper arm lies along the axis of"
        " arm_0; past it the same arm directions are reached with the shoulder turned over, and the step-by-step"
        " solution that slips there stays at the joint's far limit, where the arm cannot follow.",
    )
    parser.add_argument("--com-cost", type=float, default=10.0, help="Weight of the center of mass at --com-target-x.")
    parser.add_argument(
        "--com-target-x",
        type=float,
        default=COM_TARGET_X,
        help="Where the whole robot's center of mass is held, ahead of the base origin [m]. The point of the support"
        " triangle that is equally far from its edges is at 0.092; torso_1 pays 1.6 N*m per millimeter for it.",
    )
    parser.add_argument(
        "--com-lateral-scale", type=float, default=0.1, help="Scale of --com-cost sideways, where hip sway moves it."
    )
    parser.add_argument(
        "--hip-sway-gain", type=float, default=1.5, help="Robot hip sideways shift per meter of the dancer's; 0 = off."
    )
    parser.add_argument("--hip-sway-cost", type=float, default=20.0, help="Weight of the hip sway task.")
    parser.add_argument(
        "--hip-roll-gain", type=float, default=1.0, help="Robot hip roll per radian of the dancer's pelvis roll."
    )
    parser.add_argument(
        "--hip-pitch-gain", type=float, default=1.5, help="Robot hip pitch per radian of the dancer's pelvis pitch."
    )
    parser.add_argument("--hip-angle-cost", type=float, default=20.0, help="Weight of the pelvis pitch task.")
    parser.add_argument(
        "--hip-roll-cost",
        type=float,
        default=5.0,
        help="Weight of the pelvis roll task; roll and sway share torso_0, so a high weight shrinks the sway.",
    )
    parser.add_argument(
        "--chest-roll-source",
        choices=("chest", "pelvis"),
        default="chest",
        help="Roll of the robot's chest: the dancer's chest roll, or the dancer's pelvis roll times --chest-roll-gain."
        " The hip link takes the pelvis roll times --hip-roll-gain either way (weight --hip-roll-cost).",
    )
    parser.add_argument(
        "--chest-roll-cost", type=float, default=3.0, help="Weight of the chest's roll (pitch and yaw weigh 3)."
    )
    parser.add_argument(
        "--chest-roll-gain",
        type=float,
        default=2.0,
        help="Chest roll per radian of the dancer's pelvis roll, with --chest-roll-source pelvis.",
    )
    parser.add_argument("--task-gain", type=float, default=0.05, help="Fraction of the task error corrected per step.")
    parser.add_argument(
        "--arm-task-gain",
        type=float,
        default=0.1,
        help="--task-gain of the elbow, wrist and hand tasks: the arms follow with a time constant of dt / gain."
        " Above about 0.12 the reaction of the stopping arms exceeds the torque of torso_1.",
    )
    parser.add_argument(
        "--elbow-cost",
        type=float,
        default=4.0,
        help="Weight of the elbow position (link_*_arm_3) against the wrist's 4. At 1 the arm, held back by its speed"
        " limit, kept the hand on its target with the elbow out to the side (6.0-6.6 s of the 63-75 clip: 37 cm off).",
    )
    parser.add_argument(
        "--arm-smoothing", type=float, default=0.04, help="--smoothing of the keypoints the arm segments come from [s]."
    )
    parser.add_argument(
        "--arm-joints-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only the arm joints serve the elbow and wrist tasks. Their targets move with the shoulders, so the"
        " torso does not have to help; when it may, sharp arms drag it along.",
    )
    parser.add_argument("--acceleration-cost", type=float, default=1e-2, help="Cost of joint acceleration [s^2/rad].")
    parser.add_argument(
        "--braking",
        type=float,
        nargs=3,
        default=(2.0, 6.0, 5.0),
        metavar=("TORSO", "ARM", "HEAD"),
        help="Deceleration toward position limits [rad/s^2]: joints slow down before a limit instead of hitting it.",
    )
    parser.add_argument(
        "--torso-velocity-scale", type=float, default=0.85, help="Fraction of the URDF torso velocity limits."
    )
    parser.add_argument("--head-velocity", type=float, default=1.0, help="Velocity limit of the head joints [rad/s].")
    parser.add_argument(
        "--base-yaw",
        choices=("fixed", "follow"),
        default="fixed",
        help="fixed: the base keeps its starting heading and torso_5 turns the chest where the dancer faces (works the"
        " same on Model A without its base, and leaves the wheels to the path); follow: the base turns with the"
        " dancer's pelvis and torso_5 takes up only its lag.",
    )
    parser.add_argument(
        "--max-twist",
        type=float,
        default=None,
        help="Largest heading the torso twist takes up [rad]: the base's yaw lag (follow, default 0.8) or the"
        " dancer's whole heading (fixed, default 1.57; torso_5 turns +-2.36).",
    )
    parser.add_argument(
        "--wheel-speed-limit",
        type=float,
        default=WHEEL_SPEED_LIMIT,
        help=f"Largest wheel speed [rad/s] (default {WHEEL_SPEED_LIMIT * 60.0 / (2.0 * math.pi):.0f} rpm). The base"
        " command is scaled down as a whole so that the fastest mecanum wheel,"
        f" (|vx| + |vy| + {MECANUM_LX_LY} |wz|) / {MECANUM_RADIUS}, stays below it; 0 turns the limit off.",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=0.04,
        help="Clearance kept between links [m]; the controller lag carries arms closer than planned.",
    )
    parser.add_argument(
        "--base-velocity",
        type=float,
        nargs=3,
        default=REFERENCE_BASE_VELOCITY,
        help="Body-frame velocity limits vx vy wz of the base path [m/s, m/s, rad/s] (default %(default)s,"
        " motion_io.REFERENCE_BASE_VELOCITY).",
    )
    parser.add_argument(
        "--base-acceleration",
        type=float,
        nargs=3,
        default=REFERENCE_BASE_ACCELERATION,
        help="Body-frame acceleration limits ax ay alpha of the base path [m/s^2, m/s^2, rad/s^2] (default"
        " %(default)s, motion_io.REFERENCE_BASE_ACCELERATION).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Retarget with the options ``argv`` (the command line if None) and write the motion; returns the exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.range_margin_fraction < 0.5:
        parser.error(f"--range-margin-fraction must be in [0, 0.5), got {args.range_margin_fraction}")
    if args.max_twist is None:
        args.max_twist = 1.57 if args.base_yaw == "fixed" else 0.8

    keypoints, names, source = load_keypoints(args.keypoints, args.rate, args.smoothing, args.settle_time)
    idx = {n: i for i, n in enumerate(names)}
    arm_keypoints = load_keypoints(args.keypoints, args.rate, args.arm_smoothing, args.settle_time)[0]
    joint = lambda name: keypoints[:, idx[name]]  # noqa: E731
    num_frames, dt = len(keypoints), 1.0 / args.rate
    # the clip without the held last pose: what the dancer's reference values (medians, heights) are taken over
    clip = slice(0, num_frames - int(round(round(args.settle_time * source["fps"]) / source["fps"] * args.rate)))

    # -- base: pelvis path and heading. With a fixed base the robot faces the camera, so "front" is the camera
    # direction: a dancer facing the camera leaves torso_5 at zero, whatever way she faces in the first frame.
    # A following base starts where the dancer starts (the runtime resets the odometry there).
    left = joint("LeftLeg") - joint("RightLeg")
    yaw_h = np.unwrap(np.arctan2(-left[:, 0], left[:, 1]))
    yaw_h = gaussian_filter1d(yaw_h, 0.1 * args.rate, mode="nearest")
    if args.base_yaw == "fixed":
        # the unwrapped heading's turn nearest the camera direction
        yaw_zero = CAMERA_FACING_YAW + 2.0 * np.pi * np.round((yaw_h[0] - CAMERA_FACING_YAW) / (2.0 * np.pi))
    else:
        yaw_zero = yaw_h[0]
    pelvis = joint("Hips")
    offset = rot_z(-yaw_zero) @ (pelvis - pelvis[0]).T
    dancer_base = np.stack([args.path_scale * offset[0], args.path_scale * offset[1], yaw_h - yaw_zero], axis=1)
    path = dancer_base.copy()
    if args.base_yaw == "fixed":
        path[:, 2] = 0.0
    base_pose = limit_base_path(
        path,
        1.0 / args.rate,
        np.array(args.base_velocity),
        np.array(args.base_acceleration),
        wheel_speed=args.wheel_speed_limit * MECANUM_RADIUS if args.wheel_speed_limit > 0 else None,
        lever=MECANUM_LX_LY,
    )
    # the heading the base does not take (all of it with --base-yaw fixed) is taken up by the torso twist
    yaw_lag = dancer_base[:, 2] - base_pose[:, 2]

    # -- dancer's joints in the heading frame of the pelvis (x forward, z up, origin under the pelvis)
    to_heading = rot_z(-yaw_h)

    def local(name):
        p = joint(name) - np.concatenate([pelvis[:, :2], np.zeros((num_frames, 1))], axis=1)
        return np.einsum("tij,tj->ti", to_heading, p)

    def local_arm(name):
        """:func:`local` of the less smoothed keypoints the arm segments come from."""
        p = arm_keypoints[:, idx[name]] - np.concatenate([pelvis[:, :2], np.zeros((num_frames, 1))], axis=1)
        return np.einsum("tij,tj->ti", to_heading, p)

    # the dancer's hand (wrist to middle knuckle) in the frame of her forearm (forearm axis, elbow plane)
    hand_frame = {"used": "elbow-plane"}
    joint_frame = None
    if args.hand_frame == "joint":
        joint_frame = hand_in_forearm_joint_frame(args.keypoints, args.rate, args.hand_smoothing, args.settle_time)
        if joint_frame is None:
            print("the keypoint file has no joint rotations: the hand is measured against the elbow plane")
    if joint_frame is not None:
        hand_in_forearm, spread = joint_frame
        hand_frame = {"used": "joint", "elbow_normal_spread_deg": spread}
    else:
        hand_keypoints = load_keypoints(args.keypoints, args.rate, args.hand_smoothing, args.settle_time)[0]
        hand_in_forearm = {}
        for side, human in SIDES.items():
            arm, fore, hand, knuckle = (
                hand_keypoints[:, idx[f"{human}{name}"]] for name in ("Arm", "ForeArm", "Hand", "HandMiddle1")
            )
            frames = continuous_forearm_frames(arm, fore, hand, args.min_elbow_flexion)
            hand_in_forearm[side] = np.einsum("tji,tj->ti", frames, knuckle - hand)

    lag = rot_z(np.clip(yaw_lag, -args.max_twist, args.max_twist))
    chest_r = lag @ anatomical_frame(local("Neck1") - local("Spine1"), local("LeftArm") - local("RightArm"))
    head_up = local("HeadEnd") - local("Neck2")
    eyes = 0.5 * (local("LeftEye") + local("RightEye"))
    head_r = lag @ anatomical_frame(head_up, np.cross(head_up, eyes - local("Head")))
    chest_height = local("Chest")[:, 2]
    chest_height_ref = np.percentile(chest_height[clip], 80)
    # hip sway: the pelvis's sideways offset from the middle of the feet, in the heading frame, around its median
    feet = 0.5 * (local("LeftFoot") + local("RightFoot"))
    hip_sway = local("Hips")[:, 1] - feet[:, 1]
    hip_sway = gaussian_filter1d(hip_sway - np.median(hip_sway[clip]), 0.05 * args.rate, mode="nearest")
    # pelvis angles in the heading frame, around their medians: roll (left hip up > 0) and pitch (leaning forward > 0)
    pelvis_r = anatomical_frame(local("Spine1") - local("Hips"), local("LeftLeg") - local("RightLeg"))
    pelvis_roll = np.arctan2(pelvis_r[:, 2, 1], pelvis_r[:, 1, 1])
    pelvis_pitch = np.arctan2(pelvis_r[:, 0, 2], pelvis_r[:, 2, 2])
    smooth_angle = lambda a: gaussian_filter1d(a - np.median(a[clip]), 0.05 * args.rate, mode="nearest")  # noqa: E731
    pelvis_roll, pelvis_pitch = smooth_angle(pelvis_roll), smooth_angle(pelvis_pitch)
    chest_target_r = chest_r
    if args.chest_roll_source == "pelvis":
        # the chest keeps the dancer's chest pitch and yaw but rolls with the pelvis
        rpy = np.array([pin.rpy.matrixToRpy(r) for r in chest_r])
        chest_target_r = np.array(
            [
                pin.rpy.rpyToMatrix(args.chest_roll_gain * roll, p, y)
                for roll, (_, p, y) in zip(pelvis_roll, rpy, strict=True)
            ]
        )

    # -- robot
    full, model = reduced_model(args.urdf)
    data = model.createData()
    q0 = pin.neutral(model)
    pin.framesForwardKinematics(model, data, q0)
    frame = lambda name: model.getFrameId(name)  # noqa: E731
    # chest reference: its pose in the dance stance (upright, so its rotation equals the zero pose's)
    q_stance = q0.copy()
    for name, value in DANCE_STANCE.items():
        q_stance[model.joints[model.getJointId(name)].idx_q] = value
    pin.framesForwardKinematics(model, data, q_stance)
    torso_link0 = data.oMf[frame("link_torso_5")].copy()
    hip_link0 = data.oMf[frame("link_torso_3")].translation.copy()
    hip_rotation0 = data.oMf[frame("link_torso_3")].rotation.copy()
    pin.framesForwardKinematics(model, data, q0)
    head_link0 = data.oMf[frame("link_head_2")].rotation.copy()
    ratios = {}
    for side, human in SIDES.items():
        shoulder, elbow, wrist = (data.oMf[frame(f"link_{side}_arm_{k}")].translation for k in (1, 3, 6))
        upper_h = np.median(np.linalg.norm(local(f"{human}ForeArm") - local(f"{human}Arm"), axis=1)[clip])
        fore_h = np.median(np.linalg.norm(local(f"{human}Hand") - local(f"{human}ForeArm"), axis=1)[clip])
        ratios[side] = (np.linalg.norm(elbow - shoulder) / upper_h, np.linalg.norm(wrist - elbow) / fore_h)

    # limits: margin inside the position limits, scaled velocity limits
    ids = [model.getJointId(n) for n in JOINT_NAMES]
    q_index = [model.joints[i].idx_q for i in ids]
    # a fraction of the ranges load_model keeps to (the core's): the ranges of the dance task's USD, whose 95 % the
    # task clamps its targets to
    range_margin = joint_range_margins(
        model.lowerPositionLimit[q_index],
        model.upperPositionLimit[q_index],
        args.limit_margin,
        args.range_margin_fraction,
    )
    model.lowerPositionLimit[q_index] += range_margin
    model.upperPositionLimit[q_index] -= range_margin
    # the shoulder roll (positive on the left arm, negative on the right) stays on the near side of 90 degrees
    for side in SIDES:
        i = model.joints[model.getJointId(f"{side}_arm_1")].idx_q
        model.lowerPositionLimit[i] = max(model.lowerPositionLimit[i], -args.shoulder_roll_limit)
        model.upperPositionLimit[i] = min(model.upperPositionLimit[i], args.shoulder_roll_limit)
    # margins this wide leave a joint no range, and the IK would run on inverted bounds
    for name, i in zip(JOINT_NAMES, q_index, strict=True):
        if model.lowerPositionLimit[i] > model.upperPositionLimit[i]:
            parser.error(
                f"{name} has no range left inside --limit-margin {args.limit_margin}, --range-margin-fraction"
                f" {args.range_margin_fraction} and --shoulder-roll-limit {args.shoulder_roll_limit}"
            )
    model.velocityLimit[:] *= args.velocity_scale
    for name in JOINT_NAMES[:6]:
        model.velocityLimit[model.joints[model.getJointId(name)].idx_v] *= (
            args.torso_velocity_scale / args.velocity_scale
        )
    # the head tracks slowly in the vendor simulator and needs little speed to look along with the dance
    for name in ("head_0", "head_1"):
        model.velocityLimit[model.joints[model.getJointId(name)].idx_v] = args.head_velocity
    acceleration = np.zeros(model.nv)
    for i, name in zip(ids, JOINT_NAMES, strict=False):
        acceleration[model.joints[i].idx_v] = (
            args.acceleration[0]
            if name.startswith("torso")
            else args.acceleration[1]
            if "arm" in name
            else args.acceleration[2]
        )
    braking = np.zeros(model.nv)
    for i, name in zip(ids, JOINT_NAMES, strict=False):
        braking[model.joints[i].idx_v] = (
            args.braking[0] if name.startswith("torso") else args.braking[1] if "arm" in name else args.braking[2]
        )
    acceleration_limit = JointMotionLimit(model, ids, acceleration, braking)
    limits = [acceleration_limit]
    torque_limit_ = JointTorqueLimit(model, ids, list(JOINT_NAMES), args.torque_margin) if args.torque_limit else None
    if torque_limit_ is not None:
        limits.append(torque_limit_)
    # the base's acceleration in its own frame: the links feel it like gravity
    base_velocity = np.gradient(base_pose, dt, axis=0)
    base_acceleration_w = np.gradient(base_velocity[:, :2], dt, axis=0)
    c_, s_ = np.cos(base_pose[:, 2]), np.sin(base_pose[:, 2])
    base_acceleration_b = np.stack(
        [
            c_ * base_acceleration_w[:, 0] + s_ * base_acceleration_w[:, 1],
            -s_ * base_acceleration_w[:, 0] + c_ * base_acceleration_w[:, 1],
        ],
        axis=1,
    )

    q = q_stance.copy()
    q = np.clip(q, model.lowerPositionLimit, model.upperPositionLimit)
    ready = q.copy()
    collision_model, collision_pairs = build_collision_model(model, args.urdf)
    configuration = pink.Configuration(
        model, data, q, collision_model=collision_model, collision_data=pin.GeometryData(collision_model)
    )
    barrier = SelfCollisionBarrier(
        n_collision_pairs=len(collision_pairs),
        gain=args.barrier_gain,
        safe_displacement_gain=1.0,
        d_min=args.min_distance,
    )
    barriers = [barrier]
    # task gain < 1: each step corrects part of the error, a first-order follow with time constant dt / gain,
    # instead of saturating the velocity and reversing it from one step to the next
    gain = args.task_gain
    arm_gain = args.arm_task_gain
    # orientation cost per axis of the chest frame (roll about its forward axis, pitch, yaw)
    torso_task = FrameTask(
        "link_torso_5", position_cost=[0.2, 0.2, 2.0], orientation_cost=[args.chest_roll_cost, 3.0, 3.0], gain=gain
    )
    head_task = FrameTask("link_head_2", position_cost=0.0, orientation_cost=0.5, gain=gain)
    arm_columns = {s: [model.joints[model.getJointId(f"{s}_arm_{i}")].idx_v for i in range(7)] for s in SIDES}

    def arm_task(frame: str, side: str, position_cost: float) -> FrameTask:
        if args.arm_joints_only:
            return JointsOnlyFrameTask(
                frame, arm_columns[side], position_cost=position_cost, orientation_cost=0.0, gain=arm_gain
            )
        return FrameTask(frame, position_cost=position_cost, orientation_cost=0.0, gain=arm_gain)

    elbow_tasks = {s: arm_task(f"link_{s}_arm_3", s, args.elbow_cost) for s in SIDES}
    wrist_tasks = {s: arm_task(f"link_{s}_arm_6", s, 4.0) for s in SIDES}
    # the hand: the gripper (ee_*, pointing along its -z) turns toward the dancer's hand direction (wrist to middle
    # knuckle); only the two tilts are weighted. The turn about the pointing axis (arm_6, whose axis that is) is left
    # to the wrist posture task
    # served by the wrist joints only: turning the hand must not move the arm off its wrist target
    hand_tasks = {
        s: JointsOnlyFrameTask(
            f"ee_{s}",
            [model.joints[model.getJointId(f"{s}_arm_{i}")].idx_v for i in (4, 5, 6)],
            position_cost=0.0,
            orientation_cost=[args.hand_cost, args.hand_cost, 0.0],
            gain=arm_gain,
        )
        for s in SIDES
    }
    posture = PostureTask(cost=0.02)
    posture.set_target(ready)
    # the wrist targets are the wrist centers, where the axes of arm_4, 5 and 6 meet: those joints do not move them
    # and nothing else holds the hands; keep them near the dance stance unless the arm needs them
    wrist_rows = [model.joints[model.getJointId(f"{s}_arm_{i}")].idx_v for s in SIDES for i in (4, 5, 6)]
    wrist_posture = JointPostureTask(wrist_rows, cost=args.wrist_posture_cost)
    wrist_posture.set_target(ready)
    # whole-robot center of mass toward the middle of the support triangle: the upper body has to carry its share.
    # Pinocchio's fixed-base model leaves the root link out of its center of mass, so the base link's mass and
    # center of mass come from the URDF and the upper body's target is set to put the whole robot's where it belongs
    upper_mass = pin.computeTotalMass(model)
    base_mass, base_com = base_inertial(args.urdf)
    base_com = base_com[:2]
    support_center = np.array([args.com_target_x, 0.0])
    com_target = np.zeros(3)
    com_target[:2] = (support_center * (upper_mass + base_mass) - base_mass * base_com) / upper_mass
    # the hip sway moves the center of mass sideways on purpose: hold it more loosely there
    com_task = ComTask(cost=[args.com_cost, args.com_cost * args.com_lateral_scale, 0.0], gain=gain)
    # the robot's hip height (link_torso_3, above torso_0..2) follows the dancer's hip sway sideways: torso_0 leans
    # the lower torso and the chest task brings the chest back upright with torso_4
    hip_task = FrameTask("link_torso_3", position_cost=[0.0, args.hip_sway_cost, 0.0], orientation_cost=0.0, gain=gain)
    # the robot's hip link takes the dancer's pelvis roll and pitch (torso_0 for roll, torso_1/2 for pitch)
    hip_angle_task = FrameTask(
        "link_torso_3",
        position_cost=0.0,
        orientation_cost=[args.hip_roll_cost, args.hip_angle_cost, 0.0],
        gain=gain,
    )
    com_task.set_target(com_target)
    smooth = LowAccelerationTask(cost=args.acceleration_cost)
    smooth.set_last_integration(np.zeros(model.nv), dt)
    tasks = [torso_task, head_task, *elbow_tasks.values(), *wrist_tasks.values(), posture, smooth, com_task]
    if args.wrist_posture_cost > 0:
        tasks.append(wrist_posture)
    if args.hand_cost > 0:
        tasks.extend(hand_tasks.values())
    if args.hip_sway_gain > 0:
        tasks.append(hip_task)
    if args.hip_roll_gain > 0 or args.hip_pitch_gain > 0:
        tasks.append(hip_angle_task)

    wrist_targets = [dict() for _ in range(num_frames)]
    elbow_targets = [dict() for _ in range(num_frames)]

    def set_targets(k: int, arm_k: int) -> None:
        """Targets of the body tasks at frame ``k`` and of the arm tasks at frame ``arm_k``."""
        rotation = chest_target_r[k] @ torso_link0.rotation
        position = torso_link0.translation.copy()
        position[2] += args.height_gain * (chest_height[k] - chest_height_ref)
        torso_task.set_target(pin.SE3(rotation, position))
        hip = hip_link0.copy()
        hip[1] += args.hip_sway_gain * hip_sway[k]
        hip_task.set_target(pin.SE3(np.eye(3), hip))
        tilt = pin.rpy.rpyToMatrix(args.hip_roll_gain * pelvis_roll[k], args.hip_pitch_gain * pelvis_pitch[k], 0.0)
        hip_angle_task.set_target(pin.SE3(hip_rotation0 @ tilt, np.zeros(3)))
        head_task.set_target(pin.SE3(head_r[k] @ head_link0, np.zeros(3)))
        # arm segments in the dancer's chest frame, mapped onto the robot's current chest frame
        robot_chest = configuration.get_transform_frame_to_world("link_torso_5").rotation @ torso_link0.rotation.T
        to_robot = robot_chest @ chest_r[arm_k].T
        for side, human in SIDES.items():
            shoulder = configuration.get_transform_frame_to_world(f"link_{side}_arm_1").translation
            upper = to_robot @ (local_arm(f"{human}ForeArm")[arm_k] - local_arm(f"{human}Arm")[arm_k])
            fore = to_robot @ (local_arm(f"{human}Hand")[arm_k] - local_arm(f"{human}ForeArm")[arm_k])
            elbow = shoulder + ratios[side][0] * upper
            wrist = elbow + ratios[side][1] * fore
            elbow_tasks[side].set_target(pin.SE3(np.eye(3), elbow))
            wrist_tasks[side].set_target(pin.SE3(np.eye(3), wrist))
            wrist_targets[arm_k][side] = wrist
            elbow_targets[arm_k][side] = elbow
            # the dancer's wrist bend: her hand in the frame of her forearm, carried onto the robot's forearm as it
            # is now, so the bend is reproduced even where the arm itself is off
            robot_forearm = limb_frame(
                shoulder,
                configuration.get_transform_frame_to_world(f"link_{side}_arm_3").translation,
                configuration.get_transform_frame_to_world(f"link_{side}_arm_6").translation,
            )
            hand = robot_forearm @ hand_in_forearm[side][arm_k]
            hand_tasks[side].set_target(pin.SE3(point_frame(configuration, f"ee_{side}", hand), np.zeros(3)))

    # converge on the first frame (not recorded), then one bounded step per output frame
    set_targets(0, 0)
    for _ in range(400):
        velocity = pink.solve_ik(
            configuration,
            tasks,
            dt,
            "daqp",
            limits=[ConfigurationLimit(model), VelocityLimit(model)],
            barriers=barriers,
            safety_break=False,
        )
        configuration.integrate_inplace(velocity, dt)
        set_targets(0, 0)
    solution = np.zeros((num_frames, len(JOINT_NAMES)))
    clearance = np.zeros(num_frames)
    com_x = np.zeros(num_frames)
    infeasible = 0
    torque_relaxed = 0
    wrist_error = np.zeros((num_frames, 2))
    elbow_error = np.zeros((num_frames, 2))
    # the first-order follow lags by about dt / gain: aim at the keypoints that far ahead
    lead = int(round(1.0 / args.task_gain)) - 1
    arm_lead = int(round(1.0 / arm_gain)) - 1
    for k in range(num_frames):
        set_targets(min(k + lead, num_frames - 1), min(k + arm_lead, num_frames - 1))
        if torque_limit_ is not None:
            torque_limit_.base_acceleration = base_acceleration_b[k]
        try:
            velocity = pink.solve_ik(
                configuration, tasks, dt, "daqp", limits=limits, barriers=barriers, safety_break=False
            )
        except pink.exceptions.NoSolutionFound:
            # the collision barrier or the joint limits can demand more than the acceleration bound allows;
            # clearance and limits win, the step is counted
            # where the collision barrier cannot be met within the joint limits, the joints brake and the
            # step goes without it; the clearance of the result is checked afterwards
            try:
                velocity = pink.solve_ik(configuration, tasks, dt, "daqp", limits=limits, safety_break=False)
            except pink.exceptions.NoSolutionFound:
                # braking before a position limit can need more torque than the bound leaves: the limits win
                velocity = pink.solve_ik(configuration, tasks, dt, "daqp", limits=limits[:1], safety_break=False)
                torque_relaxed += 1
            infeasible += 1
        acceleration_limit.v_prev = velocity
        if torque_limit_ is not None:
            torque_limit_.v_prev = velocity
        smooth.set_last_integration(velocity, dt)
        configuration.integrate_inplace(velocity, dt)
        solution[k] = configuration.q[q_index]
        com_x[k] = (upper_mass * pin.centerOfMass(model, data, configuration.q)[0] + base_mass * base_com[0]) / (
            upper_mass + base_mass
        )
        clearance[k] = min(r.min_distance for r in configuration.collision_data.distanceResults)
        for j, side in enumerate(SIDES):
            # against the target of this frame (set when it was the look-ahead frame), not the look-ahead target
            target = wrist_targets[k].get(side, wrist_tasks[side].transform_target_to_world.translation)
            wrist_error[k, j] = np.linalg.norm(
                configuration.get_transform_frame_to_world(f"link_{side}_arm_6").translation - target
            )
            target = elbow_targets[k].get(side, elbow_tasks[side].transform_target_to_world.translation)
            elbow_error[k, j] = np.linalg.norm(
                configuration.get_transform_frame_to_world(f"link_{side}_arm_3").translation - target
            )

    window = np.full(min(int(round(args.rate)), num_frames), 1.0 / min(int(round(args.rate)), num_frames))
    metadata = {
        "source": "retarget_dance.py",
        "keypoints": str(args.keypoints.resolve()),
        "keypoint_metadata": source,
        "args": {k: str(v) for k, v in vars(args).items()},
        "base_path_deviation_m": round(float(np.linalg.norm(dancer_base[:, :2] - base_pose[:, :2], axis=1).max()), 3),
        "base_yaw_lag_rad_max": round(float(np.abs(yaw_lag).max()), 3),
        "dancer_heading_at_start_deg": round(float(np.degrees(yaw_h[0] - yaw_zero)), 1),
        "arm_ratios": {s: [round(float(r), 3) for r in v] for s, v in ratios.items()},
        "min_link_distance_m": round(float(clearance.min()), 4),
        "com_x_m": {
            "mean": round(float(com_x.mean()), 4),
            "min": round(float(com_x.min()), 4),
            "max": round(float(com_x.max()), 4),
        },
        "infeasible_ik_steps": infeasible,
        "torque_limit_relaxed_steps": torque_relaxed,
        "hand_frame": hand_frame,
        "wrist_target_error_m": {
            "mean": round(float(wrist_error.mean()), 4),
            "p95": round(float(np.percentile(wrist_error, 95)), 4),
        },
        # per arm, and the worst second of it: an arm that stops following shows here, not in the clip's mean
        "arm_target_error_m": {
            side: {
                name: {
                    "mean": round(float(error[:, j].mean()), 4),
                    "worst_second": round(float(np.convolve(error[:, j], window, mode="valid").max()), 4),
                }
                for name, error in (("elbow", elbow_error), ("wrist", wrist_error))
            }
            for j, side in enumerate(SIDES)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = write_motion(args.output, args.rate, solution, base_pose, metadata, full, args.urdf)
    print(f"wrote {args.output} ({num_frames} frames, {dt * (num_frames - 1):.2f} s)")
    worst = sorted(report["peak_speed_ratio"].items(), key=lambda kv: -kv[1])[:5]
    print(
        json.dumps(
            {
                "base_path_deviation_m": metadata["base_path_deviation_m"],
                "base_yaw_lag_rad_max": metadata["base_yaw_lag_rad_max"],
                "min_link_distance_m": metadata["min_link_distance_m"],
                "com_x_m": metadata["com_x_m"],
                "infeasible_ik_steps": infeasible,
                "wrist_target_error_m": metadata["wrist_target_error_m"],
                "arm_target_error_m": metadata["arm_target_error_m"],
                "limit_violations": report["limit_violations"],
                "support": report["support"],
                "torque_limit_relaxed_steps": torque_relaxed,
                "torque": report["torque"],
                "drive_torque_over_current_limit": report["drive_torque_over_current_limit"],
                "peak_speed_ratio": dict(worst),
                "peak_base_velocity": report["peak_base_velocity"],
                "peak_base_acceleration": report["peak_base_acceleration"],
                "verdict": report["verdict"],
            },
            indent=1,
        )
    )
    for line in verdict_messages(report):
        print(line)
    # exit status 0 unless --strict (owner decision 2026-12-01): scripts that chain on it keep working
    return verdict_exit_status(report["verdict"], strict=True) if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
