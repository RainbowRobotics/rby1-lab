# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Torque shaping of a retargeted dance motion: the joint trajectory moved the least so that its torques keep a margin.

The retargeter's IK solves one frame at a time and cannot see the torque a sharp stop asks for until the stop is
there. This stage runs after it on the whole clip, with the timing fixed, and moves the torso and arm joints so that the
torques the motion check computes (``motion_io.check_motion``) stay within ``1 - margin`` of their ratings: the link
torque within the gear's momentary rating (the URDF effort), the drive torque (link torque plus rotor inertia and
friction, ``motion_io.drive_torque``) within the drive's current-limit torque.

It is sequential convex programming: each iteration solves one sparse quadratic program (OSQP) over the clip.

* Variables: torso_0-5 and the 14 arm joints. The head and the base keep the IK's motion (the base path is the
  dancer's, the head is far inside its ratings), and so do the first and the last frame.
* Objective: ``sum w (q - q_ik)^2 + 10 sum w (second difference of q - q_ik)^2`` with ``w`` 10 on the torso, 1 on
  arm_0-3 and 0.3 on arm_4-6: the change goes to the wrists first and to the torso last, and spreads over time, so a
  stop starts braking earlier instead of lagging behind (a per-step limit can only lag, then catch up).
* Torque rows: every (frame, joint) pair within :attr:`ShapingSettings.activation` of the target, linearised with the
  free-base inverse dynamics derivatives (Pinocchio ``computeRNEADerivatives`` on ``motion_io.load_floating_model``,
  the base's motion included) and the derivatives of the rotor and friction terms. Rows are built under both
  acceleration estimates of the check: the post-check one (``motion_io.joint_derivatives``) and the one of the frame
  steps (``motion_io.one_step_accelerations``), the acceleration the IK limits and the robot is commanded. A bound on
  one estimate alone leaves the other above it. Each row is bounded at ``1 - margin - pad`` with a slack variable, so
  the program is never infeasible.
* Kept: the IK's one-step velocity and acceleration limits (at :attr:`ShapingSettings.limit_scale` of them, so the
  solver's tolerance cannot carry a step past them), its shrunk position limits, the clearance of link pairs closer
  than 5 cm (linearised, :func:`collision_model.build_collision_model`'s capsules) and a trust region per iteration.

After every program the motion is checked again exactly, with the functions of ``motion_io``. It is taken only when it
keeps the IK's limits and clearance and lowers the peak ratio; otherwise the program is solved again from the motion
before it, with half the trust region and rows also for the pairs the rejected motion pushed up (:meth:`_Shaper.run`).
The stage stops when the torques hold, after :attr:`ShapingSettings.max_iterations` programs, when the peak stops
falling (:attr:`ShapingSettings.stall_programs`) or, when it was given one, when its time budget is spent
(:attr:`ShapingSettings.max_seconds`, none by default).
It returns the input unchanged when it already holds, and never a motion that breaks a limit the input kept or has a
higher peak: when the target is not reached (``status`` ``not_held``), the last motion taken, possibly the input.

Deterministic: Pinocchio, scipy and OSQP (single thread) give the same result for the same input on one machine, unless
a time budget ends the iterations. That is why there is none by default: the programs are bounded by their number and
by the solver's iteration limit instead.
Measured on the 63-75 clip (crisp_v6 arguments, ``--range-margin-fraction 0``, ``--arm-frame heading``): see
``docs/dance_pipeline.md``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import osqp
import pinocchio as pin
import scipy.sparse as sp

_TOOLS_DIR = str(Path(__file__).resolve().parent)
# motion_io is a sibling module, not a package
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from motion_io import (  # noqa: E402
    COULOMB_VELOCITY,
    DEFAULT_URDF,
    JOINT_NAMES,
    TORQUE_ESTIMATORS,
    TORQUE_MARGIN,
    drive_parameters,
    drive_peak_torque,
    drive_torque,
    floating_motion,
    joint_derivatives,
    link_torques,
    load_floating_model,
    one_step_accelerations,
    torque_limit,
)

SHAPED_JOINTS = tuple(name for name in JOINT_NAMES if not name.startswith("head"))
"""Joints the stage moves, in :data:`motion_io.JOINT_NAMES` order: torso_0-5, right_arm_0-6, left_arm_0-6."""

STENCIL_HALF_WIDTH = 3
"""Farthest frame the acceleration estimates of ``motion_io`` read [frames]: two inside the motion, three for the
held end accelerations (:func:`_band`)."""

ITERATE_STEP_TOLERANCE = 1e-4
"""How far above its allowed value [relative] a one-step velocity or acceleration may come in the exact check of an
iterate: the solver's tolerance on a step held at the input's own excess."""

ITERATE_POSITION_TOLERANCE = 1e-6
"""How far past its allowed range a joint may come in the exact check of an iterate [rad]: the solver's tolerance."""

ITERATE_CLEARANCE_TOLERANCE = 1e-4
"""How far below its allowed value a frame's link clearance may come in the exact check of an iterate [m]; not
``motion_io.CLEARANCE_TOLERANCE``, the 2 mm the IK's barrier lets through."""

CHANGED_ANGLE = 1e-6
"""Smallest change of a joint [rad] that counts its frame in ``frames_changed``: the solver leaves changes far below
it on frames it did not mean to move."""

OSQP_SETTINGS = {
    "eps_abs": 1e-7,
    "eps_rel": 1e-7,
    "max_iter": 50000,
    "polishing": True,
    "verbose": False,
}
"""Solver settings of each program: tight tolerances, since the exact check after it decides, and polishing for an
active-set accurate solution. The most iterations a program took was 21750 (2026-12-01: 19525 on the 63-75 clip at
margin 0.3, 30 s; 21750 on 30 frames whose target cannot be reached); a program cut short there is retried with half
the trust region. Its time limit is the stage's budget left, when there is one
(:attr:`ShapingSettings.max_seconds`)."""

STOP_REASONS = ("within_target", "too_short", "iteration_limit", "stalled", "time_limit")
"""Why the iterations ended, besides ``qp_<status>`` (a program the solver could not solve): the target held, a
motion of fewer than three frames, :attr:`ShapingSettings.max_iterations` programs, no progress over
:attr:`ShapingSettings.stall_programs` programs, :attr:`ShapingSettings.max_seconds` spent."""


@dataclass(frozen=True)
class ShapingSettings:
    """Parameters of :func:`shape_torques` (the defaults are those measured on the 63-75 clip, 2026-12-01)."""

    margin: float = TORQUE_MARGIN
    """Fraction of the torque ratings kept free for the controller's corrections (``--torque-margin``)."""
    pad: float = 0.01
    """How far below ``1 - margin`` the program bounds the linearised torques: room for the linearisation error."""
    activation: float = 0.10
    """A (frame, joint) pair gets torque rows when its ratio is above ``1 - margin - activation``."""
    trust_region: float = 0.03
    """Largest change of a joint per iteration [rad]: keeps the linearisation valid."""
    smoothing_weight: float = 10.0
    """Weight of the second difference of the change against the change itself."""
    torso_weight: float = 10.0
    """Weight of the torso joints' change: the torso carries the dance's body motion and the balance."""
    arm_weight: float = 1.0
    """Weight of arm_0-3's change."""
    wrist_weight: float = 0.3
    """Weight of arm_4-6's change: the wrists' targets are the weakest in the IK."""
    max_iterations: int = 20
    """Most programs solved, rejected ones included."""
    max_seconds: float | None = None
    """Wall-clock budget of the stage [s], None for none (``--torque-shaping-seconds``). The iterations stop when it is
    spent (``time_limit``), a program within it (the solver's time limit); the motion returned is then the best one so
    far, which depends on the machine's speed and load. None by default for that reason: until 2026-12-28 the default
    was 120 s, which a 24 s clip used up to 109 s of on an idle machine and a one-minute clip exceeded (239 to 460 s),
    so the default wrote a motion above the target with a warning. Without a budget the stage is bounded by
    :attr:`max_iterations` programs of at most ``OSQP_SETTINGS["max_iter"]`` solver iterations, and
    :attr:`stall_programs` ends a target it cannot reach. On the 63-75 clip (2026-12-01) the stage took 6 s at margin
    0.15 and 66 s at 0.3 (programs of up to 30 s); at 0.5 one program took 90 s to more than 120 s."""
    stall_programs: int = 3
    """The iterations stop (``stalled``) when the peak ratio fell by less than :attr:`stall_improvement` over this
    many programs: a target the stage cannot reach costs a few programs, not :attr:`max_iterations`, and a rejected
    program is retried at a half and a quarter of the trust region before the stage gives up."""
    stall_improvement: float = 1e-3
    """Smallest fall of the peak ratio over :attr:`stall_programs` programs that counts as progress."""
    clearance_activation: float = 0.05
    """Link pairs closer than this get clearance rows [m]."""
    clearance_pad: float = 0.0005
    """A link pair may approach to ``min_distance`` plus this in a program [m]: room for the linearisation error."""
    limit_scale: float = 0.999
    """Fraction of the IK's velocity and acceleration limits that a program may use where the input stays below it."""
    slack_weight: float = 100.0
    """Cost of the square of a torque row's slack (ratio units). A row that can be met takes a slack of its multiplier
    over twice this, 2e-5 on the 63-75 clip, far inside :attr:`pad`. Heavier weights leave a program whose rows cannot
    all be met badly scaled: OSQP stopped at its iteration limit at 1e4 where it solved in 1 s at 100."""

    def __post_init__(self):
        # a bound at or below zero puts every torque row's lower end above its upper end: OSQP refuses the program
        if not 0.0 <= self.margin < 1.0 - self.pad:
            raise ValueError(f"margin must be in [0, {1.0 - self.pad:g}) with pad {self.pad:g}, got {self.margin:g}.")
        if self.trust_region <= 0.0 or self.max_iterations < 0 or self.stall_programs < 1:
            raise ValueError("trust_region must be positive, max_iterations not negative, stall_programs at least 1.")
        if self.max_seconds is not None and self.max_seconds <= 0.0:
            raise ValueError(f"max_seconds must be positive or None, got {self.max_seconds:g}.")

    @property
    def target(self) -> float:
        """Torque ratio the stage holds every joint to, under both estimates: ``1 - margin``."""
        return 1.0 - self.margin

    @property
    def bound(self) -> float:
        """Bound of the linearised torque rows: ``1 - margin - pad``."""
        return self.target - self.pad

    def joint_weights(self) -> np.ndarray:
        """Weight of each of :data:`SHAPED_JOINTS` in the objective."""
        return np.array(
            [
                self.torso_weight
                if name.startswith("torso")
                else self.arm_weight
                if int(name[-1]) <= 3
                else self.wrist_weight
                for name in SHAPED_JOINTS
            ]
        )


@dataclass
class _Estimate:
    """Torques of a motion under one acceleration estimate, as the motion check computes them."""

    link: np.ndarray
    """Link torques (T, 22) [N*m] (``motion_io.link_torques``)."""
    drive: np.ndarray
    """Drive torques (T, 22) [N*m] (``motion_io.drive_torque``)."""
    ratio: np.ndarray
    """The larger of the gear and the drive ratio (T, 22)."""
    velocity: np.ndarray
    """Joint velocities (T, 22) [rad/s] (``motion_io.joint_derivatives``, both estimates)."""
    acceleration: np.ndarray
    """Joint accelerations (T, 22) [rad/s^2] of the estimate."""

    @property
    def worst(self) -> float:
        return float(self.ratio.max())


@dataclass(frozen=True)
class _Linearisation:
    """The rows of a program, linearised at one motion: a rejected program's retry keeps them, with more torque rows."""

    active_pairs: dict[str, np.ndarray]
    """(frame, joint) pairs (T, 22) with torque rows, per estimate."""
    torque: sp.csr_matrix
    """Torque rows (R, T * 20) in ratio units (:meth:`_Shaper.torque_rows`)."""
    torque_lower: np.ndarray
    torque_upper: np.ndarray
    clearance: sp.csr_matrix
    """Clearance rows (C, T * 20) [m per rad] (:meth:`_Shaper.clearance_rows`)."""
    clearance_lower: np.ndarray


def _band(apply: Callable[[np.ndarray], np.ndarray], num_frames: int, half_width: int = STENCIL_HALF_WIDTH):
    """Diagonals (2 h + 1, T) of the matrix of a linear map of frame sequences: ``band[h + o, t]`` is the weight of
    frame ``t + o`` in output frame ``t`` (0 outside the motion).

    ``apply`` maps positions (T, K) to (T, K) column by column and reads no frame more than ``h`` away. It is probed
    with one column per residue class of ``2 h + 1`` frames, so within reach of an output frame each probe has one
    frame: the stage takes ``motion_io``'s own difference stencils, end rules included, instead of a copy of them.
    """
    period = 2 * half_width + 1
    frames = np.arange(num_frames)
    probes = (frames[:, None] % period == np.arange(period)[None, :]).astype(float)
    response = np.asarray(apply(probes))
    band = np.zeros((period, num_frames))
    for offset in range(-half_width, half_width + 1):
        source = frames + offset
        inside = (source >= 0) & (source < num_frames)
        band[offset + half_width, inside] = response[inside, source[inside] % period]
    return band


class _Clearance:
    """Distances of the capsule pairs of a fixed-base model, and their gradients in the shaped joints."""

    def __init__(self, model: pin.Model, geometry: pin.GeometryModel):
        self.model, self.geometry = model, geometry
        self.data, self.geometry_data = model.createData(), pin.GeometryData(geometry)
        self.q = pin.neutral(model)
        self.q_index = [model.joints[model.getJointId(name)].idx_q for name in JOINT_NAMES]
        self.columns = [model.joints[model.getJointId(name)].idx_v for name in SHAPED_JOINTS]

    def distances(self, frame_pos: np.ndarray) -> np.ndarray:
        """Distance of every pair [m] at one frame's joint positions (22,)."""
        self.q[self.q_index] = frame_pos
        pin.computeDistances(self.model, self.data, self.geometry, self.geometry_data, self.q)
        return np.array([result.min_distance for result in self.geometry_data.distanceResults])

    def minimum(self, joint_pos: np.ndarray) -> np.ndarray:
        """Smallest pair distance of every frame (T,) [m]."""
        return np.array([self.distances(frame_pos).min() for frame_pos in joint_pos])

    def rows(self, frame_pos: np.ndarray, activation: float) -> tuple[np.ndarray, np.ndarray]:
        """Distances (P,) of the pairs closer than ``activation`` and their gradients (P, 20) in the shaped joints."""
        distances = self.distances(frame_pos)
        close = np.flatnonzero(distances < activation)
        gradients = np.zeros((len(close), len(self.columns)))
        if len(close) == 0:
            return distances[close], gradients
        pin.computeJointJacobians(self.model, self.data, self.q)
        for n, pair_index in enumerate(close):
            pair = self.geometry.collisionPairs[int(pair_index)]
            result = self.geometry_data.distanceResults[int(pair_index)]
            # the direction from the first shape to the second, also where they overlap
            normal = np.asarray(result.normal)
            points = (result.getNearestPoint1(), result.getNearestPoint2())
            velocities = []
            for shape, point in zip((pair.first, pair.second), points, strict=True):
                joint = self.geometry.geometryObjects[shape].parentJoint
                jacobian = pin.getJointJacobian(self.model, self.data, joint, pin.LOCAL_WORLD_ALIGNED)
                lever = point - self.data.oMi[joint].translation
                velocities.append(jacobian[:3] - pin.skew(lever) @ jacobian[3:])
            gradients[n] = (normal @ (velocities[1] - velocities[0]))[self.columns]
        return distances[close], gradients


class _Shaper:
    """One run of :func:`shape_torques`: the fixed data of the problem and its iterations."""

    def __init__(
        self,
        joint_pos: np.ndarray,
        base_pose: np.ndarray,
        fps: float,
        lower: np.ndarray,
        upper: np.ndarray,
        velocity_limit: np.ndarray,
        acceleration_limit: np.ndarray,
        clearance: _Clearance | None,
        min_distance: float,
        settings: ShapingSettings,
        urdf: Path,
    ):
        self.start = time.perf_counter()
        self.reference = np.array(joint_pos, dtype=float)
        self.base_pose = np.asarray(base_pose, dtype=float)
        self.fps, self.dt = float(fps), 1.0 / float(fps)
        self.settings = settings
        self.num_frames = len(self.reference)
        self.shaped = np.array([JOINT_NAMES.index(name) for name in SHAPED_JOINTS])
        # position of each joint among the shaped ones, -1 for the head
        self.own = np.full(len(JOINT_NAMES), -1)
        self.own[self.shaped] = np.arange(len(self.shaped))

        self.floating = load_floating_model(urdf)
        self.floating_data = self.floating.createData()
        joint_v = [self.floating.joints[self.floating.getJointId(name)].idx_v for name in JOINT_NAMES]
        self.torque_index = np.ix_(joint_v, [joint_v[i] for i in self.shaped])
        self.gear_rating = np.array([torque_limit(name, urdf) for name in JOINT_NAMES])
        self.drive_rating = np.array([drive_peak_torque(name, urdf) for name in JOINT_NAMES])
        self.rotor, self.coulomb, self.viscous = drive_parameters(JOINT_NAMES, urdf=urdf)

        # what the IK kept, with the input's own excess where it went past (braking before a position limit)
        steps = np.diff(self.reference, axis=0) * self.fps
        bends = np.diff(self.reference, 2, axis=0) * self.fps**2
        self.velocity_allowed = np.maximum(np.asarray(velocity_limit, dtype=float), np.abs(steps))
        self.acceleration_allowed = np.maximum(np.asarray(acceleration_limit, dtype=float), np.abs(bends))
        self.lower = np.minimum(np.asarray(lower, dtype=float), self.reference.min(axis=0))
        self.upper = np.maximum(np.asarray(upper, dtype=float), self.reference.max(axis=0))
        self.velocity_step = settings.limit_scale * np.asarray(velocity_limit, dtype=float)[self.shaped] * self.dt
        self.acceleration_step = (
            settings.limit_scale * np.asarray(acceleration_limit, dtype=float)[self.shaped] * self.dt**2
        )
        self.clearance = clearance
        self.min_distance = min_distance
        self.clearance_floor = (
            np.minimum(clearance.minimum(self.reference), min_distance) if clearance is not None else None
        )

        # the estimates' difference stencils, from motion_io's own functions
        self.velocity_band = _band(lambda q: joint_derivatives(q, self.fps)[0], self.num_frames)
        self.acceleration_band = {
            "post_check": _band(lambda q: joint_derivatives(q, self.fps)[1], self.num_frames),
            "one_step": _band(lambda q: one_step_accelerations(q, self.fps), self.num_frames),
        }

        if self.num_frames < 3:
            return  # nothing to move: the first and the last frame are fixed (run)
        nvar = len(self.shaped)
        frames = self.num_frames
        identity = sp.identity(nvar, format="csr")
        second = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(frames - 2, frames))
        first = sp.diags([-1.0, 1.0], [0, 1], shape=(frames - 1, frames))
        self.second_difference = sp.kron(second, identity, format="csr")
        self.first_difference = sp.kron(first, identity, format="csr")
        weights = settings.joint_weights()
        smoothing = sp.diags(np.tile(weights, frames - 2))
        # sum w (q - q_ik)^2 + smoothing_weight sum w (second difference of q - q_ik)^2, as 1/2 x' P x
        self.objective = (
            2.0
            * (
                sp.diags(np.tile(weights, frames))
                + settings.smoothing_weight * self.second_difference.T @ smoothing @ self.second_difference
            )
        ).tocsc()

    def evaluate(self, joint_pos: np.ndarray) -> dict[str, _Estimate]:
        """The motion check's torques of ``joint_pos`` under both acceleration estimates."""
        velocity, post_check = joint_derivatives(joint_pos, self.fps)
        estimates = {}
        for name in TORQUE_ESTIMATORS:
            acceleration = post_check if name == "post_check" else one_step_accelerations(joint_pos, self.fps)
            step = None if name == "post_check" else acceleration
            link = link_torques(self.floating, self.fps, joint_pos, self.base_pose, joint_acceleration=step)
            drive = drive_torque(link, velocity, acceleration, self.rotor, self.coulomb, self.viscous)
            ratio = np.maximum(np.abs(link) / self.gear_rating, np.abs(drive) / self.drive_rating)
            estimates[name] = _Estimate(link, drive, ratio, velocity, acceleration)
        return estimates

    def broken_limits(self, joint_pos: np.ndarray) -> list[str]:
        """The IK guarantees ``joint_pos`` breaks, checked exactly: ``velocity``, ``acceleration``, ``position``,
        ``clearance``."""
        broken = []
        speed = np.abs(np.diff(joint_pos, axis=0)) * self.fps
        if np.any(speed > self.velocity_allowed * (1.0 + ITERATE_STEP_TOLERANCE)):
            broken.append("velocity")
        bend = np.abs(np.diff(joint_pos, 2, axis=0)) * self.fps**2
        if np.any(bend > self.acceleration_allowed * (1.0 + ITERATE_STEP_TOLERANCE)):
            broken.append("acceleration")
        if np.any(joint_pos < self.lower - ITERATE_POSITION_TOLERANCE) or np.any(
            joint_pos > self.upper + ITERATE_POSITION_TOLERANCE
        ):
            broken.append("position")
        if self.clearance is not None and np.any(
            self.clearance.minimum(joint_pos) < self.clearance_floor - ITERATE_CLEARANCE_TOLERANCE
        ):
            broken.append("clearance")
        return broken

    def active_pairs(self, estimates: dict[str, _Estimate]) -> dict[str, np.ndarray]:
        """The (frame, joint) pairs (T, 22) that get torque rows under each estimate: those within
        :attr:`ShapingSettings.activation` of the target."""
        threshold = self.settings.target - self.settings.activation
        return {name: estimate.ratio > threshold for name, estimate in estimates.items()}

    def torque_rows(
        self, joint_pos: np.ndarray, estimates: dict[str, _Estimate], active_pairs: dict[str, np.ndarray] | None = None
    ) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
        """Linearised torque rows (R, T * 20) in ratio units and their lower and upper bounds (R,), of the pairs
        ``active_pairs`` (T, 22) per estimate, :meth:`active_pairs` of ``estimates`` if None."""
        settings, frames, nvar = self.settings, self.num_frames, len(self.shaped)
        half = STENCIL_HALF_WIDTH
        offsets = np.arange(-half, half + 1)
        if active_pairs is None:
            active_pairs = self.active_pairs(estimates)
        rows, cols, values, lower, upper = [], [], [], [], []
        count = 0
        for name in TORQUE_ESTIMATORS:
            estimate = estimates[name]
            active = active_pairs[name]
            active_frames = np.flatnonzero(active.any(axis=1))
            if len(active_frames) == 0:
                continue
            q, v, a = floating_motion(
                self.floating,
                self.fps,
                joint_pos,
                self.base_pose,
                None if name == "post_check" else estimate.acceleration,
            )
            # d tau / d (position, velocity, acceleration) of the 22 joints in the shaped ones, at each active frame
            derivatives = np.empty((3, len(active_frames), len(JOINT_NAMES), nvar))
            for n, t in enumerate(active_frames):
                d_q, d_v, d_a = pin.computeRNEADerivatives(self.floating, self.floating_data, q[t], v[t], a[t])
                # Pinocchio guarantees the upper triangle of the mass matrix only
                d_a = np.triu(d_a) + np.triu(d_a, 1).T
                for m, matrix in enumerate((d_q, d_v, d_a)):
                    derivatives[m, n] = matrix[self.torque_index]
            frame_of, joint = np.nonzero(active[active_frames])
            t = active_frames[frame_of]
            d_q, d_v, d_a = (derivatives[m, frame_of, joint] for m in range(3))
            # (offset, pair, shaped joint): the torque of frame t moves with the joints of frame t + offset through the
            # configuration (offset 0), the velocity and the acceleration stencils
            velocity_weight = self.velocity_band[:, t][:, :, None]
            acceleration_weight = self.acceleration_band[name][:, t][:, :, None]
            link = velocity_weight * d_v[None] + acceleration_weight * d_a[None]
            link[half] += d_q
            # the drive also turns its rotor and overcomes its friction: on the joint's own column
            drive = link.copy()
            owned = np.flatnonzero(self.own[joint] >= 0)
            speed = estimate.velocity[t[owned], joint[owned]] / COULOMB_VELOCITY
            slope = self.viscous[joint[owned]] + self.coulomb[joint[owned]] / COULOMB_VELOCITY / np.cosh(speed) ** 2
            drive[:, owned, self.own[joint[owned]]] += (
                self.velocity_band[:, t[owned]] * slope + acceleration_weight[:, owned, 0] * self.rotor[joint[owned]]
            )
            source = t[None, :] + offsets[:, None]
            inside = ((source >= 0) & (source < frames))[:, :, None]
            column = source[:, :, None] * nvar + np.arange(nvar)
            for coefficients, torque, rating in (
                (link, estimate.link[t, joint], self.gear_rating[joint]),
                (drive, estimate.drive[t, joint], self.drive_rating[joint]),
            ):
                row = np.broadcast_to((count + np.arange(len(t)))[None, :, None], coefficients.shape)
                keep = inside & (coefficients != 0.0)
                rows.append(row[keep])
                cols.append(column[keep])
                values.append((coefficients / rating[None, :, None])[keep])
                lower.append(-settings.bound - torque / rating)
                upper.append(settings.bound - torque / rating)
                count += len(t)
        if count == 0:
            return sp.csr_matrix((0, frames * nvar)), np.zeros(0), np.zeros(0)
        matrix = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(count, frames * nvar)
        )
        return matrix, np.concatenate(lower), np.concatenate(upper)

    def clearance_rows(self, joint_pos: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        """Linearised clearance rows (C, T * 20) [m per rad] of the pairs under the activation distance, with their
        lower bounds (C,) [m]: a pair may approach to ``min_distance`` plus the pad, never closer than it is."""
        nvar = len(self.shaped)
        rows, cols, values, lower = [], [], [], []
        if self.clearance is not None:
            floor = self.min_distance + self.settings.clearance_pad
            # the first and the last frame are fixed
            for t in range(1, self.num_frames - 1):
                distances, gradients = self.clearance.rows(joint_pos[t], self.settings.clearance_activation)
                for distance, gradient in zip(distances, gradients, strict=True):
                    rows.append(np.full(nvar, len(lower)))
                    cols.append(t * nvar + np.arange(nvar))
                    values.append(gradient)
                    lower.append(min(distance, floor) - distance)
        if not lower:
            return sp.csr_matrix((0, self.num_frames * nvar)), np.zeros(0)
        matrix = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(lower), self.num_frames * nvar),
        )
        return matrix, np.array(lower)

    def linearise(
        self, joint_pos: np.ndarray, estimates: dict[str, _Estimate], active_pairs: dict[str, np.ndarray]
    ) -> _Linearisation:
        """The rows of a program at ``joint_pos``: torque rows of ``active_pairs``, clearance rows of the close
        pairs."""
        torque, torque_lower, torque_upper = self.torque_rows(joint_pos, estimates, active_pairs)
        clearance, clearance_lower = self.clearance_rows(joint_pos)
        return _Linearisation(active_pairs, torque, torque_lower, torque_upper, clearance, clearance_lower)

    def seconds_left(self) -> float | None:
        """What is left of :attr:`ShapingSettings.max_seconds` [s], None without a budget."""
        if self.settings.max_seconds is None:
            return None
        return self.settings.max_seconds - (time.perf_counter() - self.start)

    def solve(
        self, joint_pos: np.ndarray, rows: _Linearisation, trust_region: float, seconds: float | None
    ) -> tuple[np.ndarray | None, dict]:
        """One program at ``joint_pos`` with the rows ``rows`` (linearised there), a change of at most
        ``trust_region`` per joint and ``seconds`` for the solver (None: no limit): the change of the shaped joints
        (T, 20), or None if the solver did not solve it, and what the program held (rows, slack, solver status)."""
        settings, frames, nvar = self.settings, self.num_frames, len(self.shaped)
        size = frames * nvar
        shaped = joint_pos[:, self.shaped]
        flat = shaped.reshape(-1)
        torque, clearance, clearance_lower = rows.torque, rows.clearance, rows.clearance_lower
        slacks = torque.shape[0]
        # one-step velocity and acceleration as the IK bounds them; where a step is already above limit_scale of its
        # limit (the IK reaches its limits), it may stay where it is but not grow
        bend = self.second_difference @ flat
        bend_bound = np.maximum(np.tile(self.acceleration_step, frames - 2), np.abs(bend))
        step = self.first_difference @ flat
        step_bound = np.maximum(np.tile(self.velocity_step, frames - 1), np.abs(step))
        box_lower = np.maximum(-trust_region, self.lower[self.shaped] - shaped)
        box_upper = np.minimum(trust_region, self.upper[self.shaped] - shaped)
        box_lower[[0, -1]] = box_upper[[0, -1]] = 0.0

        def padded(matrix: sp.spmatrix) -> sp.spmatrix:
            return sp.hstack([matrix, sp.csr_matrix((matrix.shape[0], slacks))]) if slacks else matrix

        blocks = [padded(self.second_difference), padded(self.first_difference), padded(sp.identity(size))]
        lows = [-bend_bound - bend, -step_bound - step, box_lower.reshape(-1)]
        highs = [bend_bound - bend, step_bound - step, box_upper.reshape(-1)]
        if clearance.shape[0]:
            blocks.append(padded(clearance))
            lows.append(clearance_lower)
            highs.append(np.full(len(clearance_lower), np.inf))
        objective = self.objective
        linear = self.objective @ (shaped - self.reference[:, self.shaped]).reshape(-1)
        if slacks:
            # a slack per row, of either sign, with a quadratic cost (slack_weight): the program is never infeasible. A
            # linear cost with s >= 0 would be an exact penalty, but OSQP took 15 times longer on it (44 s against
            # 2.9 s on the 63-75 clip)
            blocks.append(sp.hstack([torque, -sp.identity(slacks)]))
            lows.append(rows.torque_lower)
            highs.append(rows.torque_upper)
            objective = sp.block_diag(
                (objective, sp.identity(slacks, format="csc") * 2.0 * settings.slack_weight), format="csc"
            )
            linear = np.concatenate([linear, np.zeros(slacks)])
        solver = osqp.OSQP()
        solver.setup(
            P=sp.triu(objective, format="csc"),
            q=linear,
            A=sp.vstack(blocks, format="csc"),
            l=np.concatenate(lows),
            u=np.concatenate(highs),
            **OSQP_SETTINGS,
            **({} if seconds is None else {"time_limit": max(seconds, 1e-3)}),
        )
        # the status is judged by run: a program the solver did not solve does not raise
        result = solver.solve(raise_error=False)
        status = str(result.info.status)
        info = {
            "torque_rows": int(slacks),
            "clearance_rows": int(clearance.shape[0]),
            "trust_region": trust_region,
            "qp_status": status,
            "qp_iterations": int(result.info.iter),
            "qp_seconds": round(float(result.info.setup_time + result.info.solve_time + result.info.polish_time), 2),
        }
        if result.x is None or status not in ("solved", "solved inaccurate") or not np.isfinite(result.x).all():
            return None, info
        change = np.array(result.x[:size]).reshape(frames, nvar)
        # the solver meets the fixed frames' equality rows to its tolerance only: they are the input's, bit for bit
        change[[0, -1]] = 0.0
        info["slack"] = float(np.max(np.abs(result.x[size:]), initial=0.0))
        return change, info

    def run(self, progress: Callable[[dict], None] | None = None) -> tuple[np.ndarray, dict]:
        """The iterations of :func:`shape_torques`: its result and report.

        Sequential convex programming with a trust region: a program's motion is taken only when it keeps the IK's
        limits and lowers the peak ratio over both estimates, checked exactly. Otherwise the next program starts from
        the same motion with half the trust region and with rows also for the pairs the rejected motion pushed within
        the activation: a pair without a row is free in the program, and a cheap second difference there can raise its
        torque far past its rating (golden G2 at margin 0.5, review of 2026-12-01: torso_1 at frame 503, at 0.33 of its
        rating without a row, went from 210 to -1477 N*m in one program). After a program that is taken the trust region
        doubles again, up to its setting.
        """
        settings = self.settings
        estimates = self.evaluate(self.reference)
        peak = _peak(estimates)
        worst = {name: [estimate.worst] for name, estimate in estimates.items()}
        held: list[bool | None] = [True]
        programs = []
        joint_pos, returned = self.reference, 0
        # the peak of the motion taken, after each program: index 0 the input
        peaks = [peak]
        stop_reason = "within_target"
        # a motion within the target, or too short to move (its first and last frame are fixed), comes back as it is
        if peak > settings.target and self.num_frames < 3:
            stop_reason = "too_short"
        elif peak > settings.target:
            stop_reason = "iteration_limit"
            trust_region = settings.trust_region
            rows = self.linearise(joint_pos, estimates, self.active_pairs(estimates))
            _notify(progress, {"iteration": 0, "worst_ratio": _worst_ratios(estimates), "seconds": self.elapsed()})
            for iteration in range(1, settings.max_iterations + 1):
                seconds = self.seconds_left()
                if seconds is not None and seconds <= 0.0:
                    stop_reason = "time_limit"
                    break
                change, info = self.solve(joint_pos, rows, trust_region, seconds)
                programs.append(info)
                candidate = candidate_estimates = None
                accepted = False
                if change is not None:
                    candidate = joint_pos.copy()
                    candidate[:, self.shaped] += change
                    candidate_estimates = self.evaluate(candidate)
                    broken = self.broken_limits(candidate)
                    candidate_peak = _peak(candidate_estimates)
                    accepted = not broken and candidate_peak < peak
                    held.append(not broken)
                    for name, estimate in candidate_estimates.items():
                        worst[name].append(estimate.worst)
                else:
                    held.append(None)
                    for values in worst.values():
                        values.append(None)
                info["accepted"] = accepted
                _notify(
                    progress,
                    {
                        "iteration": iteration,
                        "worst_ratio": None if candidate is None else _worst_ratios(candidate_estimates),
                        "accepted": accepted,
                        "limits_held": held[-1],
                        "trust_region": trust_region,
                        "qp_status": info["qp_status"],
                        "seconds": self.elapsed(),
                    },
                )
                if change is None and info["qp_status"] == "run time limit reached":
                    stop_reason = "time_limit"
                    break
                # a program cut short by the solver's iteration limit is retried smaller, like a rejected one
                if change is None and info["qp_status"] != "maximum iterations reached":
                    stop_reason = f"qp_{info['qp_status'].replace(' ', '_')}"
                    break
                if accepted:
                    joint_pos, estimates, peak, returned = candidate, candidate_estimates, candidate_peak, iteration
                    if peak <= settings.target:
                        stop_reason = "within_target"
                        break
                    trust_region = min(settings.trust_region, 2.0 * trust_region)
                    rows = self.linearise(joint_pos, estimates, self.active_pairs(estimates))
                else:
                    trust_region *= 0.5
                    if candidate_estimates is not None:
                        pushed = self.active_pairs(candidate_estimates)
                        active = {name: rows.active_pairs[name] | pushed[name] for name in TORQUE_ESTIMATORS}
                        torque, torque_lower, torque_upper = self.torque_rows(joint_pos, estimates, active)
                        rows = replace(
                            rows,
                            active_pairs=active,
                            torque=torque,
                            torque_lower=torque_lower,
                            torque_upper=torque_upper,
                        )
                peaks.append(peak)
                if (
                    iteration >= settings.stall_programs
                    and peaks[iteration - settings.stall_programs] - peak < settings.stall_improvement
                ):
                    stop_reason = "stalled"
                    break
        change = np.abs(joint_pos - self.reference)[:, self.shaped]
        report = {
            "status": "held" if peak <= settings.target else "not_held",
            "stop_reason": stop_reason,
            "margin": settings.margin,
            "target_ratio": round(settings.target, 6),
            "bound_ratio": round(settings.bound, 6),
            "iterations": len(programs),
            "returned_iteration": returned,
            # index 0 is the input, index i the motion of program i, taken or not (None: the solver gave none)
            "worst_ratio": {
                name: [None if value is None else round(value, 4) for value in values] for name, values in worst.items()
            },
            "limits_held": held,
            "worst_joint": {
                name: JOINT_NAMES[int(estimate.ratio.max(axis=0).argmax())] for name, estimate in estimates.items()
            },
            "slack_used": round(max((info.get("slack", 0.0) for info in programs), default=0.0), 6),
            "max_change_deg": {
                name: round(float(np.degrees(change[:, k].max())), 3) for k, name in enumerate(SHAPED_JOINTS)
            },
            "frames_changed": int((change.max(axis=1) > CHANGED_ANGLE).sum()),
            "programs": programs,
            "runtime_s": round(self.elapsed(), 2),
            "osqp_version": osqp.__version__,
            "settings": asdict(settings),
        }
        # the input itself, not a copy of it through the solver: bitwise what the IK wrote where nothing was needed
        return (self.reference.copy() if returned == 0 else joint_pos), report

    def elapsed(self) -> float:
        """Seconds since the stage started [s]."""
        return time.perf_counter() - self.start


def _peak(estimates: dict[str, _Estimate]) -> float:
    """The largest ratio of a motion over both estimates: what the stage lowers and holds to the target."""
    return max(estimate.worst for estimate in estimates.values())


def _worst_ratios(estimates: dict[str, _Estimate]) -> dict[str, float]:
    """The largest ratio per estimate, rounded as the report has it."""
    return {name: round(estimate.worst, 4) for name, estimate in estimates.items()}


def _notify(progress: Callable[[dict], None] | None, event: dict) -> None:
    if progress is not None:
        progress(event)


def shape_torques(
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    fps: float,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    velocity_limit: np.ndarray,
    acceleration_limit: np.ndarray,
    model: pin.Model | None = None,
    collision_model: pin.GeometryModel | None = None,
    min_distance: float = 0.04,
    settings: ShapingSettings | None = None,
    urdf: Path = DEFAULT_URDF,
    progress: Callable[[dict], None] | None = None,
) -> tuple[np.ndarray, dict]:
    """Move the torso and arm joints of a motion the least so that its torques stay within ``1 - margin`` of their
    ratings, keeping the IK's limits (module docstring).

    Args:
        joint_pos: Joint positions (T, 22) in :data:`motion_io.JOINT_NAMES` order [rad], the IK's output.
        base_pose: Base pose (T, 3): x, y [m] and yaw [rad]; not changed.
        fps: Frame rate [Hz].
        lower: Lower position limits (22,) the IK kept [rad] (its margins included).
        upper: Upper position limits (22,) [rad].
        velocity_limit: One-step velocity limits (22,) the IK kept [rad/s].
        acceleration_limit: One-step acceleration limits (22,) the IK kept [rad/s^2].
        model: Fixed-base model whose configuration holds the 22 joints (the retargeter's), for the clearance.
        collision_model: Capsules on ``model`` (:func:`collision_model.build_collision_model`); None leaves the
            clearance unchecked.
        min_distance: Clearance the IK kept [m]: pairs may approach it, never come closer than they were.
        settings: Parameters; :class:`ShapingSettings` defaults if None.
        urdf: URDF of the gear ratings (its efforts) and the free-base model; its hardware version gives the drive
            tables (``motion_io.drive_tables``).
        progress: Called with a dict before the first program (``iteration`` 0, ``worst_ratio`` per estimate of the
            input, ``seconds``) and after each (also ``accepted``, ``limits_held``, ``trust_region``, ``qp_status``;
            ``worst_ratio`` and ``limits_held`` None when the solver gave no motion): a program can take a minute.

    Returns:
        The shaped joint positions (T, 22), a copy of ``joint_pos`` when nothing was needed, and the report:
        ``status`` (``held``: both estimates within ``1 - margin`` and the limits kept; else ``not_held``),
        ``stop_reason`` (:data:`STOP_REASONS` or ``qp_<status>``), ``iterations`` (programs solved, rejected ones
        included), ``returned_iteration`` (the program whose motion is returned, 0 for the input), ``worst_ratio`` per
        estimate and program (index 0 the input), ``limits_held`` per program, ``worst_joint``, ``slack_used``,
        ``max_change_deg`` per shaped joint, ``frames_changed``, ``programs`` (rows, trust region, solver status,
        iterations and seconds, ``accepted``), ``runtime_s``, ``osqp_version`` and ``settings``.

    Raises:
        ValueError: ``joint_pos`` is not (T, 22), or a collision model comes without its model.
    """
    settings = settings if settings is not None else ShapingSettings()
    joint_pos = np.asarray(joint_pos, dtype=float)
    if joint_pos.ndim != 2 or joint_pos.shape[1] != len(JOINT_NAMES):
        raise ValueError(f"joint_pos must be (T, {len(JOINT_NAMES)}), got {joint_pos.shape}.")
    if collision_model is not None and model is None:
        raise ValueError("A collision model needs the model it is built on.")
    clearance = _Clearance(model, collision_model) if collision_model is not None else None
    shaper = _Shaper(
        joint_pos,
        base_pose,
        fps,
        lower,
        upper,
        velocity_limit,
        acceleration_limit,
        clearance,
        min_distance,
        settings,
        Path(urdf),
    )
    return shaper.run(progress)
