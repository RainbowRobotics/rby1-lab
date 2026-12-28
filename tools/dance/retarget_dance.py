# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Retarget a dancer's keypoints (from GEM-X, see ``tools/dance/gemx/export_keypoints.py``) to the RB-Y1.

The base follows the dancer's pelvis on the floor: its path and heading, relative to the first frame,
become the planar base motion. The upper body is solved frame by frame with differential inverse
kinematics (pink + Pinocchio) at the output rate, with the joint position limits shrunk by a margin (the larger of
``--limit-margin`` and ``--range-margin-fraction`` of the range) and the URDF velocity limits scaled down, so the
result respects them while keeping the timing:

* ``link_torso_5`` takes the orientation of the dancer's chest (relative to the pelvis heading) and its
  height change, which the robot makes by bending its torso;
* elbows and wrists go where the dancer's arm segments point, scaled to the robot's segment lengths, from the robot's
  own shoulders. Her segments relative to her chest are set relative to the robot's chest (``--arm-frame chest``,
  default), so the arms turn with the torso twist; ``--arm-frame heading`` (the motions up to crisp_v6) takes them in
  her heading frame, which keeps their directions relative to the base while torso_5 twists. Metadata
  ``arm_direction_error_deg`` measures both against her segments in her chest frame, over every frame and over the
  frames turned 10 degrees or more. The shoulder roll is kept below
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
  wrist centers, which they do not move). The v1.2 wrist is z-y-z: arm_6 turns the gripper about its own
  pointing axis, so the direction comes from arm_4 and arm_5 and arm_6 is left to the posture. The v1.3 wrist is
  z-y-x (``--urdf`` with its copy): arm_6 rolls the gripper about an axis across the forearm, so all three joints
  point it, within the narrower ranges of arm_5 (+-50 deg) and arm_6 (+-90 deg). The forearm frame the
  hand is measured in keeps still while her arm is straight (``--min-elbow-flexion``): the elbow plane of a straight
  arm spins, and arm_4 with it.
  ``--hand-frame joint`` takes the body model's forearm joint frame instead, which is defined there;
* the base follows the dancer's path without turning (``--base-yaw fixed``, default); torso_5 turns the chest
  where the dancer faces, up to ``--max-twist`` (``--base-yaw follow`` turns the base with the pelvis instead);
* a self-collision barrier on the URDF's capsules (the shapes of the robot's own check) keeps the arms
  ``--min-distance`` away from the torso and from each other; tracking gives way where they would meet. The
  ``link_*_arm_5`` capsule holds arm_6 and the closed gripper of v1.2; the v1.3 hand rolls out of it and has a
  capsule of its own (``rby1_lab.assets.rby1_models``). The head, the base and torso_3 have no capsule and are
  not protected (metadata ``self_collision``, ``collision_model.links_without_capsule``). Where the barrier cannot be
  kept within the joint limits it is dropped for that step, last of all the constraints (:func:`solve_step`), and the
  retargeter warns;
* the torques: a stage after the IK (``--torque-shaping``, default on, :mod:`torque_shaping`) moves the torso and arm
  joints the least so that every joint's link torque stays within ``1 - --torque-margin`` of its gear's momentary
  rating (URDF effort) and its drive torque within that of the drive's current-limit torque, under both acceleration
  estimates of the motion check, keeping the IK's speed, acceleration and position limits and its clearance (metadata
  ``torque_shaping``; the per-frame figures in the metadata are those of the shaped motion). It takes seconds at the
  default margin on a short clip and minutes on a one-minute clip, runs to its own stop rules unless
  ``--torque-shaping-seconds`` gives it a time budget, and prints its progress to stderr. ``--torque-limit`` (off by
  default) bounds the torques inside each IK step instead; its rows are approximate (:class:`JointTorqueLimit`). The
  drive tables are those of the hardware version of ``--urdf`` (``motion_io.drive_tables``); the motion records that
  version (metadata ``robot_model``).

The motion is written whatever its checks find; the checks and the retargeter's own warnings are printed, and
``--strict`` turns any of them into exit status 1.

.. code-block:: bash

    uv run --extra isaacsim python tools/dance/retarget_dance.py --keypoints tools/dance/gemx/keypoints/<clip>.npz \
        --output src/rby1_lab/assets/data/motions/<clip>.npz

From Python, the stages of :func:`main` (which adds the printed report, the warnings and the exit status); the options
are the command line's. ``tools/dance`` is not a package, so it goes on the path first (from the repository root):

.. code-block:: python

    import sys

    sys.path.insert(0, "tools/dance")
    from motion_io import write_motion
    from retarget_dance import build_parser, dancer_reference, motion_metadata, solve

    args = build_parser().parse_args(["--keypoints", "<clip>.npz", "--output", "<motion>.npz"])
    reference = dancer_reference(args)  # the dancer's targets, per output frame
    joint_pos, base_pose, diagnostics = solve(args, reference)  # IK and torque shaping, per-frame figures
    metadata = motion_metadata(args, reference, diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_motion(args.output, args.rate, joint_pos, base_pose, metadata, urdf=args.urdf)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pink
import pinocchio as pin
from pink.barriers import SelfCollisionBarrier
from pink.limits import ConfigurationLimit, Limit, VelocityLimit
from pink.tasks import ComTask, FrameTask, LowAccelerationTask, PostureTask
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))

from collision_model import build_collision_model, links_without_capsule  # noqa: E402

# limit_base_path and DANCE_STANCE live in motion_io (shared with make_test_motion); imported by name here, so
# retarget_dance.limit_base_path and retarget_dance.DANCE_STANCE keep working
from motion_io import (  # noqa: E402
    CLEARANCE_TOLERANCE,
    COM_TARGET_X,
    COMMAND_ACCELERATION_LIMIT,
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
    fixed_part_inertial,
    joint_range_margins,
    joint_value,
    limit_base_path,
    load_model,
    rby1_models,
    torque_limit,
    verdict_exit_status,
    verdict_messages,
    write_motion,
)
from support_shaping import add_arguments as add_support_arguments  # noqa: E402
from support_shaping import settings_from as support_settings_from  # noqa: E402
from support_shaping import shape_base, shortfall_warning  # noqa: E402
from torque_shaping import ShapingSettings, shape_torques  # noqa: E402

SIDES = {"right": "Right", "left": "Left"}


CAMERA_FACING_YAW = 0.5 * np.pi
"""Heading of a dancer who faces the camera, in the keypoint frame (tools/dance/gemx/export_keypoints.py: x' = x_gem,
y' = -z_gem; the static GEM-X camera looks along +z_gem, so facing it is +y')."""


def parse_joint_overrides(entries: list[str]) -> dict[str, float]:
    """``PATTERN=VALUE`` entries as an ordered pattern -> value dict (later entries win)."""
    overrides: dict[str, float] = {}
    for entry in entries:
        pattern, sep, value = entry.rpartition("=")
        if not sep or not pattern:
            raise SystemExit(f"error: expected PATTERN=VALUE, got '{entry}'")
        try:
            number = float(value)
        except ValueError:
            raise SystemExit(f"error: '{value}' in '{entry}' is not a number") from None
        if not number > 0.0:
            raise SystemExit(f"error: acceleration limits must be positive, got '{entry}'")
        overrides.pop(pattern, None)  # a repeated pattern moves to the end, so it wins over earlier ones
        overrides[pattern] = number
    return overrides


def joint_acceleration_limits(args: argparse.Namespace) -> dict[str, float]:
    """Acceleration limit of every dance joint [rad/s^2], in :data:`JOINT_NAMES` order.

    The group values of ``--acceleration`` (torso, arm, head), each no higher than what the robot is commanded with for
    that joint (:data:`motion_io.COMMAND_ACCELERATION_LIMIT`: arm_3 is below the other arm joints), then the
    ``--joint-acceleration`` entries, which set their joints exactly.
    """
    torso, arm, head = args.acceleration
    limits = {}
    for name in JOINT_NAMES:
        group = torso if name.startswith("torso") else arm if "arm" in name else head
        limits[name] = min(group, joint_value(COMMAND_ACCELERATION_LIMIT, name))
    for pattern, value in parse_joint_overrides(args.joint_acceleration).items():
        matched = [name for name in JOINT_NAMES if re.fullmatch(pattern, name)]
        if not matched:
            raise SystemExit(f"error: --joint-acceleration '{pattern}' matches no joint of {JOINT_NAMES}")
        limits.update(dict.fromkeys(matched, value))
    return limits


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
    joint is already too fast toward its limit) braking wins at either limit, so the box is never empty: the step
    then changes the velocity by more than ``a dt`` (``braking_wins``; the retargeter counts such steps in
    ``motion_limit_conflict_steps``).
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
        self.braking_wins = np.zeros(len(self.v_index), dtype=bool)
        """Joints whose last box was set by braking over the acceleration bound."""

    def compute_qp_inequalities(self, q: np.ndarray, dt: float):
        a, v_prev = self.acceleration, self.v_prev[self.v_index]
        room_up = np.maximum(self.upper - q[self.q_index], 0.0)
        room_down = np.maximum(q[self.q_index] - self.lower, 0.0)
        b = self.braking
        high_b = np.minimum(np.minimum(self.velocity, np.sqrt(2.0 * b * room_up)), room_up / dt)
        low_b = -np.minimum(np.minimum(self.velocity, np.sqrt(2.0 * b * room_down)), room_down / dt)
        high_a, low_a = v_prev + a * dt, v_prev - a * dt
        # where the boxes miss each other the joint is too fast toward a limit: braking wins at both limits alike (the
        # intersection where they meet; the two cases exclude each other)
        high = np.where(high_a < low_b, low_b, np.minimum(high_b, high_a))
        low = np.where(low_a > high_b, high_b, np.maximum(low_b, low_a))
        self.braking_wins = (high_a < low_b) | (low_a > high_b)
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

    The rows are approximate. The torques at constant velocity (gravity, base, velocity terms) are exact while the base
    does not turn: the base enters as a linear acceleration only, so with ``--base-yaw follow`` its yaw rate and yaw
    acceleration are left out (the retargeter warns). Their change over the step counts each joint's own acceleration
    only (the diagonal of the mass matrix), so the written motion can exceed ``1 - margin`` in the motion check: on the
    63-75 clip with the crisp_v6 arguments and ``--range-margin-fraction 0`` (golden G1) margin 0.15 left right_arm_3
    at 1.015 of its drive limit, 0.3 at 0.885 (2026-11-29, the same on 2026-12-01). The motion's own check (metadata
    ``feasibility``) is what counts.

    Whichever is lower binds; on arm_3 and torso_3-5 that is the drive. The margin is what the controller keeps to
    correct errors: a drive held at its current limit falls behind and then overshoots, as robots have shown. The
    gear ratings come from ``urdf``, the drive tables from its hardware version (``motion_io.drive_tables``).

    Off by default since 2026-12-01 (``--torque-limit``): the torque shaping stage after the IK (:mod:`torque_shaping`)
    holds the margin on the whole motion with the full inverse dynamics, and moves the dance less doing it.
    """

    def __init__(self, model: pin.Model, ids: list[int], names: list[str], margin: float, urdf: Path = DEFAULT_URDF):
        # an own copy: its gravity is tilted with the base's acceleration
        self.model = pin.Model(model)
        self.data = self.model.createData()
        self.v_index = np.array([model.joints[i].idx_v for i in ids])
        scale = 1.0 - margin
        self.gear = scale * np.array([torque_limit(name, urdf) for name in names])
        self.drive = scale * np.array([drive_peak_torque(name, urdf) for name in names])
        # looked up once: an IK step only evaluates motion_io's drive formula, the one the motion checks use
        self.rotor, self.coulomb, self.viscous = drive_parameters(names, urdf=urdf)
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


RETARGET_REVISION = 2
"""Metadata ``retarget_revision`` of the motions this retargeter writes; files without it are revision 1. Revision 2:
an infeasible IK step gives up the torque limit before the collision barrier, braking wins at both position limits,
the torque limit takes the base acceleration of the frame the step starts from, the arm targets follow the chest by
default (``--arm-frame``, metadata ``arm_frame``)."""

MOTION_LIMIT_STEP_TOLERANCE = 1e-5
"""How far a step's joint displacement may go past ``--acceleration`` before the step counts in
``motion_limit_conflict_steps`` [rad]: ten times the QP solver's primal tolerance (DAQP, 1e-6 on the displacement),
which alone reads 1.002 times the limit at 5 rad/s^2."""

BASE_ROTATION_WARNING_RATE = 0.1
"""Peak base yaw rate above which the retargeter warns that its torque limit leaves the base's rotation out [rad/s]."""

LISTED_STEP_TIMES = 20
"""Times [s] of the dropped-barrier and relaxed-torque steps the metadata lists (the first ones)."""


def solve_step(
    configuration: pink.Configuration,
    tasks: list,
    dt: float,
    motion_limit: Limit,
    torque_limit: Limit | None,
    barriers: list,
    solve=pink.solve_ik,
    where: str = "this step",
) -> tuple[np.ndarray, str]:
    """One IK step under the joint motion limits, the torque limit and the collision barrier, and what it gave up.

    A step whose constraints cannot all be met is solved again with fewer, in this order: the torque limit relaxed
    (tag ``torque``), then the barrier dropped (``barrier``), then both (``barrier+torque``). Clearance is the last to
    go: a relaxed torque is an approximate bound the motion check judges afterwards, a dropped barrier lets links
    collide. The joint motion limits are always kept. Without a torque limit there are two attempts.

    Returns:
        The joint velocity of the step and its tag, ``''`` when nothing was given up.

    Raises:
        RuntimeError: Not even the joint motion limits alone have a solution; ``where`` names the step.
    """
    if torque_limit is None:
        attempts = (([motion_limit], barriers, ""), ([motion_limit], None, "barrier"))
    else:
        both = [motion_limit, torque_limit]
        attempts = (
            (both, barriers, ""),
            ([motion_limit], barriers, "torque"),
            (both, None, "barrier"),
            ([motion_limit], None, "barrier+torque"),
        )
    failure = None
    for limits, step_barriers, tag in attempts:
        try:
            velocity = solve(
                configuration, tasks, dt, "daqp", limits=limits, barriers=step_barriers, safety_break=False
            )
        except pink.exceptions.NoSolutionFound as error:
            failure = error
            continue
        return velocity, tag
    raise RuntimeError(f"No IK solution at {where}, even with the joint motion limits alone.") from failure


def _step_times(times: list[float], steps: int) -> str:
    """The listed times of ``steps`` steps in a warning, ``1.23, 1.24 s`` (``...`` where the metadata lists only the
    first ones)."""
    listed = ", ".join(f"{t:g}" for t in times)
    return f"{listed}{', ...' if steps > len(times) else ''} s"


def retarget_warnings(metadata: dict, min_distance: float) -> list[str]:
    """What the retargeting gave up or could not model, one ``warning [name]: ...`` line each, from its metadata.

    ``barrier_dropped``, ``clearance`` (below ``min_distance`` less :data:`motion_io.CLEARANCE_TOLERANCE`),
    ``torque_relaxed``, ``motion_limit_conflict``, ``base_rotation`` (the torque limit on a turning base),
    ``torque_shaping`` (the shaping stage did not reach its target) and ``support_shaping`` (the base path stage did not
    reach its ZMP margin). The motion's checks (joint ranges, speeds, torques,
    support) are the verdict's (``motion_io.verdict_messages``); both count for ``--strict``. Keys a file of an older
    revision lacks count as nothing found.
    """
    lines = []
    distance, pair = metadata.get("min_link_distance_m"), metadata.get("closest_link_pair")
    closest = f"{distance} m ({pair} at {metadata.get('min_link_distance_at_s')} s)"
    dropped, relaxed = metadata.get("barrier_dropped_steps", 0), metadata.get("torque_limit_relaxed_steps", 0)
    if dropped > 0:
        lines.append(
            f"warning [barrier_dropped]: the collision barrier was dropped in {dropped} IK step(s) at"
            f" {_step_times(metadata.get('barrier_dropped_at_s', []), dropped)}: the joint motion limits could not be"
            f" met with it. Links came down to {closest}; --min-distance asked {min_distance} m."
        )
    if distance is not None and distance < min_distance - CLEARANCE_TOLERANCE:
        lines.append(
            f"warning [clearance]: links came down to {closest}, below --min-distance {min_distance} m less the"
            f" {CLEARANCE_TOLERANCE} m the barrier lets through."
        )
    if relaxed > 0:
        lines.append(
            f"warning [torque_relaxed]: the torque limit was relaxed in {relaxed} IK step(s) at"
            f" {_step_times(metadata.get('torque_limit_relaxed_at_s', []), relaxed)}: the joint motion limits could"
            " not be met with it (the collision barrier was kept, except in the steps warning [barrier_dropped] names);"
            " the torque check of the motion shows what the torques reach."
        )
    if metadata.get("motion_limit_conflict_steps", 0) > 0:
        peak = metadata.get("motion_limit_conflict_peak", {})
        peaks = ", ".join(f"{joint} {ratio:g}" for joint, ratio in peak.items())
        braking = metadata.get("motion_limit_braking_steps", 0)
        lines.append(
            "warning [motion_limit_conflict]: the joint velocity changed faster than --acceleration in"
            f" {metadata['motion_limit_conflict_steps']} step(s), {braking} of them braking before a position limit (in"
            f" the others the QP's solution went past its bound); peak per joint, times the limit: {peaks}."
        )
    torque = metadata.get("torque_limit", {})
    if torque.get("enabled") and torque.get("peak_base_yaw_rate_rad_s", 0.0) > BASE_ROTATION_WARNING_RATE:
        lines.append(
            "warning [base_rotation]: the torque limit does not model the base's rotation (peak"
            f" {torque['peak_base_yaw_rate_rad_s']:.1f} rad/s, {torque['peak_base_yaw_acceleration_rad_s2']:.0f}"
            " rad/s^2): its bounds hold only while the base does not turn."
        )
    shaping = metadata.get("torque_shaping", {})
    if shaping.get("enabled") and shaping.get("status") == "not_held":
        worst = shaping.get("worst_ratio", {})
        returned = shaping.get("returned_iteration", 0)
        reached = ", ".join(f"{name.replace('_', '-')} {values[returned]:g}" for name, values in worst.items())
        lines.append(
            "warning [torque_shaping]: torque shaping did not bring the torques within"
            f" {shaping.get('target_ratio')} of their ratings ({shaping.get('stop_reason')},"
            f" {shaping.get('iterations')} program(s), slack"
            f" {shaping.get('slack_used')}); the motion written reaches {reached} (the motion check shows the joints)."
        )
    lines.extend(shortfall_warning(metadata.get("support_shaping", {})))
    return lines


def shaping_summary(block: dict, joints: int = 5) -> dict:
    """The printed part of metadata ``torque_shaping``: status, programs, the worst ratio of each acceleration estimate
    before and after, the joints moved the most [deg] and what it cost."""
    if not block.get("enabled"):
        return {"enabled": False}
    returned = block["returned_iteration"]
    moved = sorted(block["max_change_deg"].items(), key=lambda kv: -kv[1])[:joints]
    return {
        "status": block["status"],
        "iterations": block["iterations"],
        "worst_ratio": {name: [values[0], values[returned]] for name, values in block["worst_ratio"].items()},
        "max_change_deg": dict(moved),
        "frames_changed": block["frames_changed"],
        "slack_used": block["slack_used"],
        "runtime_s": block["runtime_s"],
    }


def shaping_progress_line(event: dict, settings: ShapingSettings) -> str:
    """One line of the torque shaping stage's progress (``shape_torques``' ``progress`` events): a program can take a
    minute at deep margins, and the retargeter would look stuck without it."""
    if event["iteration"] == 0:
        budget = "" if settings.max_seconds is None else f" within {settings.max_seconds:g} s"
        return (
            f"torque shaping: {_ratio_text(event['worst_ratio'])} against a target of {settings.target:g};"
            f" at most {settings.max_iterations} program(s){budget}"
        )
    head = (
        f"torque shaping: program {event['iteration']} (trust region {event['trust_region']:.4g} rad) at"
        f" {event['seconds']:.1f} s:"
    )
    if event["worst_ratio"] is None:
        return f"{head} solver stopped ({event['qp_status']}), no motion"
    verdict = "taken" if event["accepted"] else "limits broken" if not event["limits_held"] else "peak not lower"
    return f"{head} {_ratio_text(event['worst_ratio'])}, {verdict}"


def _ratio_text(worst_ratio: dict[str, float]) -> str:
    return ", ".join(f"{name.replace('_', '-')} {value:.3f}" for name, value in worst_ratio.items())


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


ARM_SEGMENTS = ("upper_arm", "forearm")
"""Arm segments of metadata ``arm_direction_error_deg``: shoulder to elbow, elbow to wrist."""

TURNED_TWIST_DEG = 10.0
"""Torso twist [deg] from which metadata ``arm_direction_error_deg`` counts a frame as turned (its ``turned`` entry):
the two choices of ``--arm-frame`` set arm targets this far apart there, which a mean over every frame dilutes."""


def robot_arm_directions(transform: Callable[[str], pin.SE3], chest_rotation0: np.ndarray) -> np.ndarray:
    """Unit vectors ``(2, 2, 3)`` of the robot's upper arm and forearm (sides in :data:`SIDES` order), chest frame.

    The chest frame is ``link_torso_5`` turned back by its rotation in the dance stance, ``chest_rotation0``: forward,
    left and up there, the axes of the dancer's chest frame (:func:`anatomical_frame`). The segments join the points
    the arm targets are set for: shoulder (``link_*_arm_1``), elbow (``link_*_arm_3``) and wrist center
    (``link_*_arm_6``). ``transform`` gives a frame's pose in the base frame, e.g.
    ``pink.Configuration.get_transform_frame_to_world``.
    """
    chest = transform("link_torso_5").rotation @ chest_rotation0.T
    directions = np.empty((len(SIDES), len(ARM_SEGMENTS), 3))
    for j, side in enumerate(SIDES):
        shoulder, elbow, wrist = (transform(f"link_{side}_arm_{i}").translation for i in (1, 3, 6))
        # row vectors times the chest rotation: each segment in the chest frame
        directions[j] = np.stack([elbow - shoulder, wrist - elbow]) @ chest
    return directions / np.linalg.norm(directions, axis=-1, keepdims=True)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle [deg] between the vectors along the last axis of ``a`` and ``b``; atan2 keeps small angles exact."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def arm_direction_error_summary(robot: np.ndarray, dancer: np.ndarray, rate: float, twist: np.ndarray) -> dict:
    """Metadata ``arm_direction_error_deg`` from the robot's and the dancer's arm directions ``(T, 2, 2, 3)``.

    Per side and segment (:data:`ARM_SEGMENTS`), the mean over every frame and the worst one-second mean of the angle
    between the robot's segment in its chest frame (:func:`robot_arm_directions`) and hers in her chest frame at the
    same frame, and ``turned``: the mean over the frames whose torso twist ``twist`` (``(T,)`` [rad], the clipped
    heading lag torso_5 takes up) is :data:`TURNED_TWIST_DEG` or more, and how many there are (mean ``None`` without
    one). It does not depend on ``--arm-frame``: the twist ``heading`` leaves out shows here, besides how far the
    arms trail her.
    """
    error = angle_between_deg(robot, dancer)
    window_frames = min(int(round(rate)), len(error))
    window = np.full(window_frames, 1.0 / window_frames)
    turned = np.abs(twist) >= math.radians(TURNED_TWIST_DEG)
    turned_frames = int(turned.sum())
    return {
        side: {
            segment: {
                "mean": round(float(error[:, j, i].mean()), 2),
                "worst_second": round(float(np.convolve(error[:, j, i], window, mode="valid").max()), 2),
                "turned": {
                    "mean": round(float(error[turned, j, i].mean()), 2) if turned_frames else None,
                    "frames": turned_frames,
                },
            }
            for i, segment in enumerate(ARM_SEGMENTS)
        }
        for j, side in enumerate(SIDES)
    }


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
        " motions (the IK then drops the barrier for that step and warns, barrier_dropped_steps; the URDF's 5/10 does"
        " on this choreography), and with the sharp arms of --arm-task-gain 0.1 the arms need 80. Braking before a"
        " position limit may exceed them (motion_limit_conflict_steps, warned).",
    )
    parser.add_argument(
        "--joint-acceleration",
        action="append",
        default=[],
        metavar="PATTERN=VALUE",
        help="Acceleration limit [rad/s^2] of the joints whose name fully matches the regular expression PATTERN"
        " (e.g. '.*_arm_3=55'); sets them exactly, later entries over earlier ones. Repeatable. Without an entry a"
        " joint takes its --acceleration group value, at most what the robot is commanded with"
        " (rby1_drive_data.ACCELERATION_LIMIT: 60 for arm_3 under the arms' 80; '.*_arm_3=80' restores the value"
        " up to crisp_v6).",
    )
    parser.add_argument(
        "--torque-limit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also bound each joint's torque by what its gear (momentary peak, URDF effort) and its drive (current"
        " limit, with rotor and friction) allow, whichever is lower (motion_io.DRIVE_PEAK_TORQUE), inside each IK"
        " step. Approximate: each joint's row counts its own acceleration only and the base as not turning, so the"
        " written motion's torque check can land above 1 - --torque-margin (see JointTorqueLimit). Off by default"
        " since 2026-12-01 (on before): --torque-shaping holds the margin on the whole motion.",
    )
    parser.add_argument(
        "--torque-shaping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After the IK, move the torso and arm joints the least so that every joint's link and drive torque stay"
        " within 1 - --torque-margin of the gear's momentary rating and the drive's current-limit torque, under both"
        " acceleration estimates of the motion check, keeping the IK's speed, acceleration and position limits and"
        " its clearance (tools/dance/torque_shaping.py, metadata torque_shaping). Where it cannot, it warns"
        " (warning [torque_shaping]). On the 63-75 clip with the crisp_v6 arguments it brought 1.22 down to 0.84 in"
        " under a second and moved the arms by 0.47 degrees at most, the torso by 0.03 (2026-12-01). Deeper margins"
        " take longer: about a minute at 0.3, more than two at 0.5 (with nothing reached). Its progress goes to"
        " stderr. --no-torque-shaping writes the IK's motion as it is.",
    )
    parser.add_argument(
        "--torque-shaping-seconds",
        type=float,
        default=None,
        help="Time budget of --torque-shaping [s]: the stage stops when it is spent and writes the best motion so far"
        " (warning [torque_shaping] when that is above the target). Default: none, the stage ends by its own rules"
        " (target held, 20 programs, no progress over 3), so the same input gives the same motion on any machine."
        " Until 2026-12-28 the budget was 120 s, which clips longer than about 25 s exceeded.",
    )
    parser.add_argument(
        "--torque-margin",
        type=float,
        # the knob starts at the check's acceptance margin, motion_io.TORQUE_MARGIN (a test ties the two)
        default=0.15,
        help="Fraction of the torque limits kept free for the controller's corrections [-], by --torque-shaping and"
        " --torque-limit alike; in [0, 0.99) with --torque-shaping. The written motion is judged with"
        " motion_io.TORQUE_MARGIN, whatever this is. On the 63-75 clip with the crisp_v6 arguments and"
        " --range-margin-fraction 0 (golden G1) --torque-limit with 0.15 left right_arm_3 at 1.015 of its drive limit"
        " in that check, with 0.3 at 0.885 (2026-11-29).",
    )
    parser.add_argument(
        "--support-shaping",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="As the last stage, displace the base path (x and y, never the joints or the yaw) the least so that the"
        " zero-moment point of every 48 ms window keeps --support-margin inside the support polygon"
        " (tools/dance/support_shaping.py, metadata support_shaping). The stage holds the base limits the dance task"
        " commands with (motion_io.REFERENCE_BASE_VELOCITY, COMMAND_BASE_ACCELERATION, WHEEL_SPEED_LIMIT), not"
        " --base-velocity, --base-acceleration and --wheel-speed-limit, which shaped the path before it. Where the"
        " limits do not leave the margin it warns (warning [support_shaping]). Off by default: the motions up to"
        " crisp_v7 were written without it; upload_63-77_crisp_v8_heading.npz is crisp_v7_heading through this stage"
        " (margin -3.1 -> +5.1 cm, displacement 3.8 cm at most, 2026-12-10).",
    )
    add_support_arguments(parser, prefix="support-")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 when the written motion fails a check (joint ranges, URDF speeds, gear and drive"
        " torque ratings) or warns (torque margin, support, the 95 %% range the task and runtime clamp to, core"
        " ranges), or when the retargeting warns: collision barrier dropped, clearance below --min-distance less"
        " motion_io.CLEARANCE_TOLERANCE, torque limit relaxed, braking beyond --acceleration, torque limit on a"
        " turning base, torque or support shaping short of its target. The motion is written either way and every"
        " warning is printed (motion_io.feasibility_verdict, retarget_warnings); 'note:' lines do not count. Without"
        " --strict the exit status is 0 whatever the checks find.",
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
        help="--smoothing of the keypoints the hand direction comes from [s]. The direction jitters with the wrist"
        " rotation the pose estimate gives the body model, whose forward kinematics the keypoints are; the joint"
        " rotations give the same direction (2026-11-18).",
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
        help="Where the center of mass of the upper body and the base link (the whole robot's with --com-wheels) is"
        " held, ahead of the base origin [m]. The point of the support triangle that is equally far from its edges is"
        " at 0.092; torso_1 pays about 1.6 N*m per millimeter of this target (1.7 per millimeter of the whole robot's"
        " center of mass, which --com-wheels holds).",
    )
    parser.add_argument(
        "--com-wheels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Count the four wheels (10.2 kg) in the center of mass held at --com-target-x and reported as com_x_m, as"
        " the support check does. Off (the motions made so far): the base link alone, which holds the whole robot's"
        " center of mass about 3.7 mm behind the target and costs torso_1 about 6 N*m less (metadata"
        " com_includes_wheels).",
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
        " Above about 0.12 the reaction of the stopping arms exceeded the torque of torso_1 (with its 270 N*m limit"
        " of 2026-11-12).",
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
        "--arm-frame",
        choices=("chest", "heading"),
        default="chest",
        help="chest: the dancer's arm segments relative to her chest are reproduced relative to the robot's chest; the"
        " arms turn with the torso twist (torso_5). heading (the motions up to crisp_v6): the segments are taken in"
        " her heading frame and keep those directions relative to the base while torso_5 twists, so with --base-yaw"
        " fixed a dancer who faces away from the camera turns the robot's chest but not its arms. Metadata arm_frame"
        " (a file without it was made with heading); arm_direction_error_deg measures either against her segments in"
        " her chest frame, over every frame and over the frames turned 10 degrees or more ('turned').",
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
        help="Clearance kept between links [m]; the controller lag carries arms closer than planned. The soft barrier"
        " lets a motion come up to motion_io.CLEARANCE_TOLERANCE closer (warned beyond that). The robot-side gate,"
        " deploy/tools/check_motion_clearance, asks the same but never less than 3.8 cm: below 0.04 a motion that"
        " passes --strict here can fail there.",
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


class OptionError(ValueError):
    """Option values the retargeter cannot run with that the parser does not catch (ranges, margins, the URDF's
    capsules); :func:`main` reports one as a usage error, exit status 2."""


def resolve_options(args: argparse.Namespace) -> argparse.Namespace:
    """Check the options that need more than their type and fill in the defaults that depend on other options
    (--max-twist), in ``args``; returns ``args``. A second call changes nothing.

    Raises:
        OptionError: --range-margin-fraction outside [0, 0.5), --torque-margin outside what --torque-shaping holds, or
            a --torque-shaping-seconds that is no positive time.
    """
    if not 0.0 <= args.range_margin_fraction < 0.5:
        raise OptionError(f"--range-margin-fraction must be in [0, 0.5), got {args.range_margin_fraction}")
    # the stage bounds its torque rows at 1 - margin - pad: from there on OSQP refuses the program, after the whole IK
    highest_margin = 1.0 - ShapingSettings.pad
    if args.torque_shaping and not 0.0 <= args.torque_margin < highest_margin:
        raise OptionError(
            f"--torque-margin must be in [0, {highest_margin:g}) with --torque-shaping, got {args.torque_margin}"
        )
    # written so that NaN fails it too; after the whole IK the stage's own check would refuse it
    seconds = args.torque_shaping_seconds
    if seconds is not None and not 0.0 < seconds < np.inf:
        raise OptionError(f"--torque-shaping-seconds must be a time above 0 [s], got {seconds}")
    if args.max_twist is None:
        args.max_twist = 1.57 if args.base_yaw == "fixed" else 0.8
    return args


def dancer_reference(args: argparse.Namespace) -> SimpleNamespace:
    """What the robot is to follow, taken from the dancer's keypoints (``args.keypoints``) at the output rate: the
    first stage of :func:`main`, before :func:`solve`. Of the robot only its base limits enter.

    ``args`` are the retargeter's options, e.g. ``build_parser().parse_args([...])``; they are checked and completed
    first, in place (:func:`resolve_options`).

    Returns:
        A namespace whose arrays have one row per output frame (``num_frames``, the held last pose included):

        * ``keypoint_metadata``: the keypoint file's metadata; ``clip``: the frames of the clip without the pose held
          for --settle-time, which her reference values (medians, heights) are taken over;
        * ``heading`` (T,): her pelvis heading in the keypoint frame [rad, unwrapped, smoothed]; ``heading_zero``: the
          heading the base path is taken relative to (the camera's with --base-yaw fixed, her first one with follow);
        * ``dancer_base`` (T, 3): her pelvis path (times --path-scale) and heading relative to that [m, m, rad];
          ``base_pose`` (T, 3): the robot base's, within its speed, acceleration and wheel limits (yaw 0 with fixed);
        * ``yaw_lag`` (T,): the heading the base does not take [rad]; ``twist`` (T,): that within --max-twist, which
          torso_5 takes up;
        * ``chest_rotation``, ``head_rotation`` (T, 3, 3): the targets of the robot's chest and head relative to the
          base, turned by the twist (the chest rolls with her pelvis with --chest-roll-source pelvis);
          ``chest_height`` (T,) and ``chest_height_ref``: her chest height and its 80th percentile over the clip [m];
        * ``hip_sway`` (T,) [m], ``pelvis_roll`` and ``pelvis_pitch`` (T,) [rad]: around their medians over the clip;
        * ``arm_frame`` (T, 3, 3): the frame her arm segments are carried onto the robot's chest from (--arm-frame);
          ``segments``: per side, her upper arm and forearm (T, 3) in her heading frame, from the arm keypoints
          (--arm-smoothing) [m]; ``segment_lengths``: per side, her median upper-arm and forearm lengths over the
          clip, which the robot's arm targets are scaled by, from the body keypoints (--smoothing), not the arm
          keypoints of ``segments`` [m]; ``arm_directions`` (T, 2, 2, 3): her segments as unit vectors
          in her chest frame (sides in :data:`SIDES` order, segments :data:`ARM_SEGMENTS`);
        * ``hand_in_forearm``: per side, her hand (wrist to middle knuckle) in her forearm's frame (T, 3);
          ``hand_frame``: which frame that is (metadata ``hand_frame``).

    Raises:
        OptionError: See :func:`resolve_options`.
    """
    # before the keypoints are read: a margin the shaping stage cannot hold would fail only after the whole IK
    resolve_options(args)
    keypoints, names, source = load_keypoints(args.keypoints, args.rate, args.smoothing, args.settle_time)
    idx = {n: i for i, n in enumerate(names)}
    arm_keypoints = load_keypoints(args.keypoints, args.rate, args.arm_smoothing, args.settle_time)[0]
    joint = lambda name: keypoints[:, idx[name]]  # noqa: E731
    num_frames = len(keypoints)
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

    twist = np.clip(yaw_lag, -args.max_twist, args.max_twist)
    lag = rot_z(twist)
    # the dancer's chest in her heading frame; turned by the twist it is the robot chest's target relative to the base
    chest_anat = anatomical_frame(local("Neck1") - local("Spine1"), local("LeftArm") - local("RightArm"))
    chest_r = lag @ chest_anat
    # the frame her arm segments are taken in before solve carries them onto the robot's chest: her chest, or her chest
    # turned by the twist, which cancels the robot chest's twist and leaves the segments as they are in her heading
    # frame (--arm-frame heading)
    arm_r = chest_anat if args.arm_frame == "chest" else chest_r
    # her upper arm and forearm (T, 3) per side in her heading frame, from the less smoothed arm keypoints
    segments = {}
    for side, human in SIDES.items():
        her_shoulder, her_elbow, her_wrist = (local_arm(f"{human}{name}") for name in ("Arm", "ForeArm", "Hand"))
        segments[side] = (her_elbow - her_shoulder, her_wrist - her_elbow)
    # and as unit vectors (T, 2, 2, 3) in her chest frame: what arm_direction_error_deg compares the robot's with
    dancer_arm_directions = np.stack(
        [np.stack([np.einsum("tji,tj->ti", chest_anat, s) for s in segments[side]], axis=1) for side in SIDES], axis=1
    )
    dancer_arm_directions /= np.linalg.norm(dancer_arm_directions, axis=-1, keepdims=True)
    # her segment lengths over the clip, which the robot's arm targets are scaled by
    segment_lengths = {
        side: (
            np.median(np.linalg.norm(local(f"{human}ForeArm") - local(f"{human}Arm"), axis=1)[clip]),
            np.median(np.linalg.norm(local(f"{human}Hand") - local(f"{human}ForeArm"), axis=1)[clip]),
        )
        for side, human in SIDES.items()
    }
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

    return SimpleNamespace(
        keypoint_metadata=source,
        num_frames=num_frames,
        clip=clip,
        heading=yaw_h,
        heading_zero=yaw_zero,
        dancer_base=dancer_base,
        base_pose=base_pose,
        yaw_lag=yaw_lag,
        twist=twist,
        chest_rotation=chest_target_r,
        chest_height=chest_height,
        chest_height_ref=chest_height_ref,
        head_rotation=head_r,
        hip_sway=hip_sway,
        pelvis_roll=pelvis_roll,
        pelvis_pitch=pelvis_pitch,
        arm_frame=arm_r,
        segments=segments,
        segment_lengths=segment_lengths,
        arm_directions=dancer_arm_directions,
        hand_in_forearm=hand_in_forearm,
        hand_frame=hand_frame,
    )


def solve(
    args: argparse.Namespace, reference: SimpleNamespace, *, progress: Callable[[str], None] | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """The robot's joint motion for the dancer's reference of :func:`dancer_reference`: the second stage of
    :func:`main`.

    Converges on the first frame, takes one IK step per output frame (:func:`solve_step`) and, with --torque-shaping,
    shapes the torques of the whole motion (:func:`torque_shaping.shape_torques`); every per-frame figure is then
    measured again on the shaped motion, so the diagnostics describe the motion returned.

    Args:
        args: The options the reference was made with; checked again first (:func:`resolve_options`), as a caller may
            have changed them since.
        reference: The dancer's reference.
        progress: Called with each progress line of the torque shaping stage (a program can take a minute); None
            keeps the stage quiet.

    Returns:
        The joint positions (T, 22) in :data:`motion_io.JOINT_NAMES` order [rad]; the base pose (T, 3) they go with,
        a copy of ``reference.base_pose`` (the IK does not move the base); and the diagnostics, a dict of arrays with
        one row per frame:

        * ``clearance_m`` (T,): the distance of the closest capsule pair [m]; ``closest_pair`` (T,): its index in
          ``collision_pairs``;
        * ``com_x_m`` (T,): the center of mass ahead of the base origin [m] (the wheels with --com-wheels);
        * ``wrist_target_m``, ``elbow_target_m`` (T, 2, 3): each frame's own arm targets in the base frame [m], set
          when it was the look-ahead frame of a step; NaN on frames 1 .. arm lead - 1, which never are (the arm lead
          is ``round(1 / --arm-task-gain) - 1`` frames); ``wrist_error_m``, ``elbow_error_m`` (T, 2): how far
          ``link_*_arm_6`` and ``link_*_arm_3`` are from them [m], NaN on the frames without them;
        * ``arm_directions`` (T, 2, 2, 3): the robot's upper arms and forearms in its chest frame
          (:func:`robot_arm_directions`);
        * ``step_tag`` (T,): what the frame's IK step gave up (:func:`solve_step`; ``''`` nothing);
        * ``motion_limit_conflict`` (T,): the step changed a joint velocity faster than --acceleration;
          ``motion_limit_braking`` (T,): braking before a position limit set the bound of one of those joints;
          ``motion_limit_excess`` (T, 22): each such joint's velocity change over --acceleration * dt, 0 for the
          others;

        and, of the run: ``arm_ratios`` (per side, the robot's upper arm and forearm over hers), ``collision_pairs``,
        ``collision_shapes``, ``links_without_capsule`` (:func:`collision_model.links_without_capsule`) and
        ``torque_shaping`` (metadata ``torque_shaping``). Sides are in :data:`SIDES` order.

    Raises:
        OptionError: See :func:`resolve_options`; or the margins leave a joint no range, or the URDF has no capsules
            on an arm.
        RuntimeError: An IK step has no solution even with the joint motion limits alone.
    """
    # before the IK: a margin the shaping stage cannot hold would fail only after it
    resolve_options(args)
    num_frames, dt = reference.num_frames, 1.0 / args.rate
    base_pose = reference.base_pose

    # -- robot
    _, model = reduced_model(args.urdf)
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
    for side in SIDES:
        shoulder, elbow, wrist = (data.oMf[frame(f"link_{side}_arm_{k}")].translation for k in (1, 3, 6))
        upper_h, fore_h = reference.segment_lengths[side]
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
            raise OptionError(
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
    for i, value in zip(ids, joint_acceleration_limits(args).values(), strict=True):
        acceleration[model.joints[i].idx_v] = value
    braking = np.zeros(model.nv)
    for i, name in zip(ids, JOINT_NAMES, strict=False):
        braking[model.joints[i].idx_v] = (
            args.braking[0] if name.startswith("torso") else args.braking[1] if "arm" in name else args.braking[2]
        )
    acceleration_limit = JointMotionLimit(model, ids, acceleration, braking)
    torque_limit_ = None
    if args.torque_limit:
        torque_limit_ = JointTorqueLimit(model, ids, list(JOINT_NAMES), args.torque_margin, urdf=args.urdf)
        if Path(args.urdf).resolve() != DEFAULT_URDF.resolve():
            used = rby1_models.model_for_urdf(args.urdf)
            print(f"note: gear ratings from {args.urdf}; drive tables of Model {used.name} {used.version}")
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
    try:
        collision_model, collision_pairs = build_collision_model(model, args.urdf)
    except ValueError as error:
        raise OptionError(str(error)) from error
    unprotected = links_without_capsule(args.urdf)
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
    # Pinocchio's fixed-base model leaves its root out of the center of mass, so the fixed part's mass and center of
    # mass are added and the upper body's target is set to put the whole robot's where it belongs. With --com-wheels
    # the fixed part is the reduced model's root, the base link and the four locked wheels (99.8 kg), as in the
    # support check; without it the URDF's base link alone (89.7 kg), as the motions made before 2026-12: their whole
    # center of mass sits about 3.7 mm behind --com-target-x
    upper_mass = pin.computeTotalMass(model)
    base_mass, base_com = fixed_part_inertial(model) if args.com_wheels else base_inertial(args.urdf)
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

    # each frame's own arm targets, set when it is the look-ahead frame of a step
    wrist_target = np.full((num_frames, len(SIDES), 3), np.nan)
    elbow_target = np.full_like(wrist_target, np.nan)

    def set_targets(k: int, arm_k: int) -> None:
        """Targets of the body tasks at frame ``k`` and of the arm tasks at frame ``arm_k``."""
        rotation = reference.chest_rotation[k] @ torso_link0.rotation
        position = torso_link0.translation.copy()
        position[2] += args.height_gain * (reference.chest_height[k] - reference.chest_height_ref)
        torso_task.set_target(pin.SE3(rotation, position))
        hip = hip_link0.copy()
        hip[1] += args.hip_sway_gain * reference.hip_sway[k]
        hip_task.set_target(pin.SE3(np.eye(3), hip))
        tilt = pin.rpy.rpyToMatrix(
            args.hip_roll_gain * reference.pelvis_roll[k], args.hip_pitch_gain * reference.pelvis_pitch[k], 0.0
        )
        hip_angle_task.set_target(pin.SE3(hip_rotation0 @ tilt, np.zeros(3)))
        head_task.set_target(pin.SE3(reference.head_rotation[k] @ head_link0, np.zeros(3)))
        # arm segments in the dancer's arm frame (--arm-frame), mapped onto the robot's current chest frame
        robot_chest = configuration.get_transform_frame_to_world("link_torso_5").rotation @ torso_link0.rotation.T
        to_robot = robot_chest @ reference.arm_frame[arm_k].T
        for j, side in enumerate(SIDES):
            shoulder = configuration.get_transform_frame_to_world(f"link_{side}_arm_1").translation
            upper = to_robot @ reference.segments[side][0][arm_k]
            fore = to_robot @ reference.segments[side][1][arm_k]
            elbow = shoulder + ratios[side][0] * upper
            wrist = elbow + ratios[side][1] * fore
            elbow_tasks[side].set_target(pin.SE3(np.eye(3), elbow))
            wrist_tasks[side].set_target(pin.SE3(np.eye(3), wrist))
            wrist_target[arm_k, j] = wrist
            elbow_target[arm_k, j] = elbow
            # the dancer's wrist bend: her hand in the frame of her forearm, carried onto the robot's forearm as it
            # is now, so the bend is reproduced even where the arm itself is off
            robot_forearm = limb_frame(
                shoulder,
                configuration.get_transform_frame_to_world(f"link_{side}_arm_3").translation,
                configuration.get_transform_frame_to_world(f"link_{side}_arm_6").translation,
            )
            hand = robot_forearm @ reference.hand_in_forearm[side][arm_k]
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
    closest_pair = np.zeros(num_frames, dtype=int)
    com_x = np.zeros(num_frames)
    step_tag = [""] * num_frames
    conflict = np.zeros(num_frames, dtype=bool)
    braking_won = np.zeros(num_frames, dtype=bool)
    excess = np.zeros((num_frames, len(acceleration_limit.v_index)))
    wrist_error = np.zeros((num_frames, len(SIDES)))
    elbow_error = np.zeros((num_frames, len(SIDES)))
    arm_directions = np.zeros_like(reference.arm_directions)

    def measure_frame(k: int) -> None:
        """The per-frame figures of frame ``k`` from the configuration as it is: center of mass, clearance, arm
        directions and arm target errors. The IK loop measures each frame it solves; after torque shaping every frame
        is measured again, so the figures describe the motion returned."""
        com_x[k] = (upper_mass * pin.centerOfMass(model, data, configuration.q)[0] + base_mass * base_com[0]) / (
            upper_mass + base_mass
        )
        distances = [r.min_distance for r in configuration.collision_data.distanceResults]
        closest_pair[k] = int(np.argmin(distances))
        clearance[k] = distances[closest_pair[k]]
        arm_directions[k] = robot_arm_directions(configuration.get_transform_frame_to_world, torso_link0.rotation)
        for j, side in enumerate(SIDES):
            # against the target of this frame (set when it was the look-ahead frame), not the look-ahead target; NaN
            # on a frame without one
            wrist_error[k, j] = np.linalg.norm(
                configuration.get_transform_frame_to_world(f"link_{side}_arm_6").translation - wrist_target[k, j]
            )
            elbow_error[k, j] = np.linalg.norm(
                configuration.get_transform_frame_to_world(f"link_{side}_arm_3").translation - elbow_target[k, j]
            )

    # the first-order follow lags by about dt / gain: aim at the keypoints that far ahead
    lead = int(round(1.0 / args.task_gain)) - 1
    arm_lead = int(round(1.0 / arm_gain)) - 1
    for k in range(num_frames):
        set_targets(min(k + lead, num_frames - 1), min(k + arm_lead, num_frames - 1))
        if torque_limit_ is not None:
            # the step starts from frame k - 1 (the converged first pose for frame 0): that frame's base acceleration
            torque_limit_.base_acceleration = base_acceleration_b[max(k - 1, 0)]
        velocity, step_tag[k] = solve_step(
            configuration, tasks, dt, acceleration_limit, torque_limit_, barriers, where=f"frame {k} ({k * dt:.2f} s)"
        )
        # a velocity change beyond --acceleration: braking before a position limit won over it (JointMotionLimit), or
        # the QP's solution missed its bound by more than the solver's tolerance
        change = np.abs(velocity - acceleration_limit.v_prev)[acceleration_limit.v_index]
        bound = acceleration_limit.acceleration * dt
        over = (change - bound) * dt > MOTION_LIMIT_STEP_TOLERANCE
        if over.any():
            conflict[k] = True
            braking_won[k] = acceleration_limit.braking_wins[over].any()
            excess[k, over] = change[over] / bound[over]
        acceleration_limit.v_prev = velocity
        if torque_limit_ is not None:
            torque_limit_.v_prev = velocity
        smooth.set_last_integration(velocity, dt)
        configuration.integrate_inplace(velocity, dt)
        solution[k] = configuration.q[q_index]
        measure_frame(k)

    torque_shaping = {"enabled": False}
    if args.torque_shaping:
        shaping_settings = ShapingSettings(margin=args.torque_margin, max_seconds=args.torque_shaping_seconds)

        def progress_line(event: dict) -> None:
            progress(shaping_progress_line(event, shaping_settings))

        shaped, report = shape_torques(
            solution,
            base_pose,
            args.rate,
            # the limits the IK kept: shrunk ranges, scaled speeds, --acceleration (JOINT_NAMES order, as ids)
            lower=acceleration_limit.lower,
            upper=acceleration_limit.upper,
            velocity_limit=acceleration_limit.velocity,
            acceleration_limit=acceleration_limit.acceleration,
            model=model,
            collision_model=collision_model,
            min_distance=args.min_distance,
            settings=shaping_settings,
            urdf=args.urdf,
            progress=None if progress is None else progress_line,
        )
        torque_shaping = {"enabled": True, **report}
        if not np.array_equal(shaped, solution):
            solution = shaped
            for k in range(num_frames):
                q_frame = configuration.q.copy()
                q_frame[q_index] = solution[k]
                configuration.update(q_frame)
                measure_frame(k)

    diagnostics = {
        "clearance_m": clearance,
        "closest_pair": closest_pair,
        "com_x_m": com_x,
        "wrist_target_m": wrist_target,
        "elbow_target_m": elbow_target,
        "wrist_error_m": wrist_error,
        "elbow_error_m": elbow_error,
        "arm_directions": arm_directions,
        "step_tag": np.array(step_tag),
        "motion_limit_conflict": conflict,
        "motion_limit_braking": braking_won,
        "motion_limit_excess": excess,
        "arm_ratios": ratios,
        "collision_pairs": collision_pairs,
        "collision_shapes": len(collision_model.geometryObjects),
        "links_without_capsule": unprotected,
        "torque_shaping": torque_shaping,
    }
    # a copy: editing the returned pose must not change the reference that motion_metadata measures the base against
    return solution, base_pose.copy(), diagnostics


def motion_metadata(args: argparse.Namespace, reference: SimpleNamespace, diagnostics: dict) -> dict:
    """The metadata :func:`main` writes with the motion, from the options, the dancer's reference and the diagnostics
    of :func:`solve` (:func:`motion_io.write_motion` adds the motion's own check, ``feasibility``)."""
    dt = 1.0 / args.rate
    clearance, com_x = diagnostics["clearance_m"], diagnostics["com_x_m"]
    # frames 1 .. arm_lead - 1 never get arm targets of their own (frame 0's are set before the first step, the
    # look-ahead starts at arm_lead): their error would be against another frame's target
    measured = ~np.isnan(diagnostics["wrist_target_m"][:, 0, 0])
    wrist_error, elbow_error = diagnostics["wrist_error_m"][measured], diagnostics["elbow_error_m"][measured]
    window_frames = min(int(round(args.rate)), len(wrist_error))
    window = np.full(window_frames, 1.0 / window_frames)
    base_yaw_rate = np.gradient(reference.base_pose, dt, axis=0)[:, 2]
    worst_frame = int(clearance.argmin())
    # times of the steps that gave something up (solve_step tags), from Python ints: numpy's round differs
    torque_relaxed_at = [round(k * dt, 2) for k, tag in enumerate(diagnostics["step_tag"]) if "torque" in tag]
    barrier_dropped_at = [round(k * dt, 2) for k, tag in enumerate(diagnostics["step_tag"]) if "barrier" in tag]
    conflict_peak = diagnostics["motion_limit_excess"].max(axis=0)
    collision_pairs = diagnostics["collision_pairs"]
    return {
        "source": "retarget_dance.py",
        "keypoints": str(args.keypoints.resolve()),
        "keypoint_metadata": reference.keypoint_metadata,
        "args": {k: str(v) for k, v in vars(args).items()},
        "base_path_deviation_m": round(
            float(np.linalg.norm(reference.dancer_base[:, :2] - reference.base_pose[:, :2], axis=1).max()), 3
        ),
        "base_yaw_lag_rad_max": round(float(np.abs(reference.yaw_lag).max()), 3),
        "dancer_heading_at_start_deg": round(float(np.degrees(reference.heading[0] - reference.heading_zero)), 1),
        "arm_ratios": {s: [round(float(r), 3) for r in v] for s, v in diagnostics["arm_ratios"].items()},
        "min_link_distance_m": round(float(clearance.min()), 4),
        "com_x_m": {
            "mean": round(float(com_x.mean()), 4),
            "min": round(float(com_x.min()), 4),
            "max": round(float(com_x.max()), 4),
        },
        # steps whose constraints could not all be met (solve_step)
        "infeasible_ik_steps": int(np.count_nonzero(diagnostics["step_tag"] != "")),
        "torque_limit_relaxed_steps": len(torque_relaxed_at),
        "hand_frame": reference.hand_frame,
        # over the frames with a target of their own (``frames``)
        "wrist_target_error_m": {
            "mean": round(float(wrist_error.mean()), 4),
            "p95": round(float(np.percentile(wrist_error, 95)), 4),
            "frames": int(measured.sum()),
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
        # the center of mass held and reported (com_x_m) counts the wheels (--com-wheels)
        "com_includes_wheels": args.com_wheels,
        "barrier_dropped_steps": len(barrier_dropped_at),
        "barrier_dropped_at_s": barrier_dropped_at[:LISTED_STEP_TIMES],
        "torque_limit_relaxed_at_s": torque_relaxed_at[:LISTED_STEP_TIMES],
        # steps whose velocity changed faster than --acceleration allows, and those of them where braking before a
        # position limit set the bound (the others: the QP's solution missed it)
        "motion_limit_conflict_steps": int(np.count_nonzero(diagnostics["motion_limit_conflict"])),
        "motion_limit_braking_steps": int(np.count_nonzero(diagnostics["motion_limit_braking"])),
        # largest velocity change of a step over --acceleration * dt, per joint that went beyond it
        "motion_limit_conflict_peak": {
            JOINT_NAMES[i]: round(float(conflict_peak[i]), 3)
            for i in np.argsort(-conflict_peak, kind="stable")
            if conflict_peak[i] > 0.0
        },
        "min_link_distance_at_s": round(worst_frame * dt, 2),
        "closest_link_pair": collision_pairs[diagnostics["closest_pair"][worst_frame]],
        # what the barrier keeps clear: links of the arms and the head without a capsule are not, unless another
        # capsule holds them (the link_*_arm_5 capsule holds arm_6 and the closed gripper)
        "self_collision": {
            "shapes": diagnostics["collision_shapes"],
            "pairs": len(collision_pairs),
            "moving_links_without_shape": diagnostics["links_without_capsule"],
        },
        "torque_limit": {
            "enabled": args.torque_limit,
            "margin": args.torque_margin,
            "target_ratio": round(1.0 - args.torque_margin, 6) if args.torque_limit else 1.0,
            "gear_ratings_urdf": str(args.urdf) if args.torque_limit else None,
            # its torques take the base's linear acceleration only (JointTorqueLimit)
            "base_rotation_modelled": False,
            "peak_base_yaw_rate_rad_s": round(float(np.abs(base_yaw_rate).max()), 3),
            "peak_base_yaw_acceleration_rad_s2": round(float(np.abs(np.gradient(base_yaw_rate, dt)).max()), 3),
        },
        "retarget_revision": RETARGET_REVISION,
        # the limits the IK kept: --acceleration under the commanded per-joint limits, then --joint-acceleration
        "joint_acceleration_limit": joint_acceleration_limits(args),
        # what the arm segments were taken in (--arm-frame; a file without it was made with 'heading')
        "arm_frame": args.arm_frame,
        # every frame, the robot's arms at frame k against hers at frame k, not against a target
        "arm_direction_error_deg": arm_direction_error_summary(
            diagnostics["arm_directions"], reference.arm_directions, args.rate, reference.twist
        ),
        # the stage after the IK (--torque-shaping); a file without it was not shaped
        "torque_shaping": diagnostics["torque_shaping"],
    }


def main(argv: list[str] | None = None) -> int:
    """Retarget with the options ``argv`` (the command line if None) and write the motion; returns the exit code.

    The stages: :func:`dancer_reference`, :func:`solve`, :func:`motion_metadata`, with ``--support-shaping``
    :func:`support_shaping.shape_base`, and ``motion_io.write_motion``; main adds the printed report, the warnings and
    the exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    # read before the IK: a bad --support-* value stops here, not after the solve
    support_settings = support_settings_from(args, prefix="support-") if args.support_shaping else None
    try:
        reference = dancer_reference(args)
        solution, base_pose, diagnostics = solve(
            args, reference, progress=lambda line: print(line, file=sys.stderr, flush=True)
        )
    except OptionError as error:
        parser.error(str(error))
    num_frames, dt = len(solution), 1.0 / args.rate
    metadata = motion_metadata(args, reference, diagnostics)
    metadata["support_shaping"] = {"enabled": False}
    if support_settings is not None:
        # the joints are final here: the stage moves the base under them, so the figures above stay those of the IK
        base_pose, shaped = shape_base(args.rate, solution, base_pose, support_settings, args.urdf)
        metadata["support_shaping"] = {"enabled": True, **shaped}
    warnings_ = retarget_warnings(metadata, args.min_distance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = write_motion(args.output, args.rate, solution, base_pose, metadata, urdf=args.urdf)
    print(f"wrote {args.output} ({num_frames} frames, {dt * (num_frames - 1):.2f} s)")
    worst = sorted(report["peak_speed_ratio"].items(), key=lambda kv: -kv[1])[:5]
    print(
        json.dumps(
            {
                "base_path_deviation_m": metadata["base_path_deviation_m"],
                "base_yaw_lag_rad_max": metadata["base_yaw_lag_rad_max"],
                "min_link_distance_m": metadata["min_link_distance_m"],
                "com_x_m": metadata["com_x_m"],
                "infeasible_ik_steps": metadata["infeasible_ik_steps"],
                "wrist_target_error_m": metadata["wrist_target_error_m"],
                "arm_target_error_m": metadata["arm_target_error_m"],
                "limit_violations": report["limit_violations"],
                "support": report["support"],
                "torque_limit_relaxed_steps": metadata["torque_limit_relaxed_steps"],
                "torque": report["torque"],
                "drive_torque_over_current_limit": report["drive_torque_over_current_limit"],
                "peak_speed_ratio": dict(worst),
                "peak_base_velocity": report["peak_base_velocity"],
                "peak_base_acceleration": report["peak_base_acceleration"],
                "verdict": report["verdict"],
                "barrier_dropped_steps": metadata["barrier_dropped_steps"],
                "motion_limit_conflict_steps": metadata["motion_limit_conflict_steps"],
                "min_link_distance_at_s": metadata["min_link_distance_at_s"],
                "closest_link_pair": metadata["closest_link_pair"],
                "arm_frame": args.arm_frame,
                "arm_direction_error_deg": metadata["arm_direction_error_deg"],
                "torque_shaping": shaping_summary(metadata["torque_shaping"]),
                "support_shaping": {k: v for k, v in metadata["support_shaping"].items() if k != "iterations"},
            },
            indent=1,
        )
    )
    for line in [*verdict_messages(report), *warnings_]:
        print(line)
    collision = metadata["self_collision"]
    if collision["moving_links_without_shape"]:
        bare = collision["moving_links_without_shape"]
        # the v1.2 roll link hangs inside the forearm capsule; a hardware version with a hand capsule does not list it
        held = (
            "link_*_arm_6 and the closed gripper are inside link_*_arm_5; the head is not"
            if any(name.endswith("_arm_6") for name in bare)
            else "the head is inside none"
        )
        print(
            f"note: the self-collision barrier ({collision['shapes']} capsules, {collision['pairs']} pairs) has no"
            f" shape on {', '.join(bare)}: those links are kept clear only inside another link's capsule ({held})."
        )
    # exit status 0 unless --strict (owner decision 2026-12-01): scripts that chain on it keep working
    if not args.strict:
        return 0
    return 1 if warnings_ else verdict_exit_status(report["verdict"], strict=True)


if __name__ == "__main__":
    raise SystemExit(main())
