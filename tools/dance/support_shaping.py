# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the base path of a dance motion so that its zero-moment point keeps a margin inside the support polygon.

The joints stay as they are; only the base's x and y change (the yaw is kept). A horizontal acceleration of the base
leaves the vertical reaction alone, so the zero-moment point (ZMP) is affine in it::

    dp = -(M c_z / F_z) R(yaw)^T a

with the robot's mass ``M``, the height ``c_z`` of its center of mass, the vertical reaction ``F_z`` and the added
acceleration ``a`` of the base in the motion frame. One quadratic program over the whole motion (OSQP) finds the
displacement ``d`` (T, 2) from the motion's own base path [m]::

    min  |a|^2 + jerk_time^2 |da/dt|^2 + (4 / tau^4) |d|^2 + rho |s|^2
    s.t. edge distance of every ZMP window + s >= margin,  s >= 0
         body-frame speed, acceleration and wheel-rim limits of the displaced path
         d = 0 at the first frames and over the last ``hold`` seconds, |d| <= max_shift

``tau`` is the time constant of the base's return to its path where the margin allows it: the displacement and the
acceleration that removes it weigh the same when the return takes about that long. The slack ``s`` keeps the program
solvable where the limits do not leave the margin; the report then says how much is missing.

The exact check of the tools (:func:`motion_io.support_zmp`, the 48 ms windows the dance task rewards) is taken after
every solve and the program linearised again on what it missed (the model is exact for the acceleration; the base's
motion also turns the wheels' reaction a little).

Standalone, on a motion file::

    python tools/dance/support_shaping.py MOTION.npz OUTPUT.npz

or as the retargeter's last stage (``retarget_dance.py --support-shaping``). The defaults made
``upload_63-77_crisp_v8_heading.npz`` from ``upload_63-77_crisp_v7_heading.npz``: reference margin -3.1 -> +5.1 cm,
largest displacement 3.8 cm. Its policy (v17) kept the measured ZMP inside the support on the robot (2026-12-11).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp
from motion_dynamics import ZMP_WINDOW, joint_derivatives, support_reaction
from motion_io import (
    COMMAND_BASE_ACCELERATION,
    DEFAULT_URDF,
    MECANUM_LX_LY,
    MECANUM_RADIUS,
    REFERENCE_BASE_VELOCITY,
    SUPPORT_POLYGON,
    WHEEL_SPEED_LIMIT,
    load_floating_model,
    motion_urdf,
    read_motion,
    support_edge_distances,
    support_zmp,
    verdict_messages,
    write_motion,
)

SOLVER_PAD = 0.001
"""Margin asked beyond the setting [m]: the solver's tolerance, so that the exact check reads the setting."""

SLACK_WEIGHT = 1e6
"""Weight of the squared margin shortfall [1/m^2] against the squared added acceleration [m^2/s^4]: a millimetre of
missing margin costs as much as 1 m/s^2 over a frame, so the slack is used only where the limits leave no choice."""

PINNED_FRAMES = 3
"""Frames at each end without displacement: the end-point derivatives of the tools read two frames in."""

MARGIN_TOLERANCE = 1e-4
"""Shortfall of the exact margin that still counts as reached [m]."""


@dataclass(frozen=True)
class SupportShapingSettings:
    """What :func:`shape_base` is asked for."""

    margin: float = 0.05
    """ZMP distance to keep from every edge of the support polygon [m]: the margin the dance task rewards."""
    tau: float = 0.6
    """Time constant of the base's return to its path [s]. Shorter keeps the base closer and accelerates more."""
    jerk_time: float = 0.03
    """Weight of the added acceleration's rate, as a time [s]: smooths the added acceleration over about that long."""
    max_shift: float = 0.5
    """Largest displacement from the path [m]."""
    hold: float = 0.3
    """No displacement over the last seconds [s], so the motion ends where it did."""
    iterations: int = 3
    """Programs solved at most: each linearises on what the exact check of the one before missed."""


def linear_operator(num_frames: int, function: Callable[[np.ndarray], np.ndarray]) -> sp.csr_matrix:
    """The matrix (T, T) of a linear ``function`` of a (T, K) signal's columns, from applying it to the identity."""
    return sp.csr_matrix(function(np.eye(num_frames)))


def window_mean(num_frames: int, frames: int) -> sp.csr_matrix:
    """Moving average over ``frames`` frames as a matrix (T - frames + 1, T): the windows of the support check."""
    rows = num_frames - frames + 1
    return sp.diags([np.full(rows, 1.0 / frames)] * frames, range(frames), shape=(rows, num_frames)).tocsr()


def edge_normals(polygon: Sequence[Sequence[float]]) -> np.ndarray:
    """Inward unit normals (E, 2) of a counter-clockwise polygon's edges, in the order of
    :func:`motion_io.support_edge_distances`."""
    corners = np.asarray(polygon, dtype=float)
    edge = np.roll(corners, -1, axis=0) - corners
    return np.stack((-edge[:, 1], edge[:, 0]), axis=1) / np.linalg.norm(edge, axis=1, keepdims=True)


def shape_base(
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    settings: SupportShapingSettings = SupportShapingSettings(),  # noqa: B008  (frozen)
    urdf: Path = DEFAULT_URDF,
) -> tuple[np.ndarray, dict]:
    """Displace a motion's base path so that its ZMP keeps ``settings.margin``.

    Args:
        fps: Frame rate [Hz].
        joint_pos: Joint positions (T, 22) in ``motion_io.JOINT_NAMES`` order [rad]; not changed.
        base_pose: Base pose (T, 3): x, y [m] and yaw [rad] in the motion frame.
        settings: Margin, return time and limits.
        urdf: URDF of the free-base model the support check uses.

    Returns:
        The base pose (T, 3) with the displaced x and y, and the report that goes into the motion's metadata
        (``support_shaping``): the settings, each program's status and exact margin, the displacement and the
        acceleration it added. ``reached`` says whether the exact margin is the one asked for.
    """
    model = load_floating_model(urdf)
    num_frames, dt = len(joint_pos), 1.0 / fps
    cos, sin = np.cos(base_pose[:, 2]), np.sin(base_pose[:, 2])
    force, _, com = support_reaction(model, fps, joint_pos, base_pose)
    mass = float(sum(inertia.mass for inertia in model.inertias))

    # the derivatives the inverse dynamics count (motion_dynamics.joint_derivatives) and those of the limit checks
    # (np.gradient, as motion_io.check_motion and write_motion)
    acceleration_op = linear_operator(num_frames, lambda eye: joint_derivatives(eye, fps)[1])
    gradient = linear_operator(num_frames, lambda eye: np.gradient(eye, dt, axis=0))
    window_frames = min(max(int(round(ZMP_WINDOW * fps)), 1), num_frames)
    mean = window_mean(num_frames, window_frames)
    windows = mean.shape[0]
    normals = edge_normals(SUPPORT_POLYGON)

    # the unknown is (dx (T), dy (T)) in the motion frame; these give its body-frame components after ``op``
    turn_cos, turn_sin = sp.diags(cos), sp.diags(sin)

    def body_x(op: sp.spmatrix) -> sp.spmatrix:
        return sp.hstack([turn_cos @ op, turn_sin @ op])

    def body_y(op: sp.spmatrix) -> sp.spmatrix:
        return sp.hstack([-turn_sin @ op, turn_cos @ op])

    # windowed ZMP displacement per unit base displacement: dp = -(M c_z / F_z) R^T a
    gain = sp.diags(1.0 / (mean @ force[:, 2])) @ mean @ sp.diags(mass * com[:, 2])
    zmp_x, zmp_y = -gain @ body_x(acceleration_op), -gain @ body_y(acceleration_op)
    edge_distance = [normals[e, 0] * zmp_x + normals[e, 1] * zmp_y for e in range(len(normals))]

    # speed, acceleration and wheel-rim limits of path + displacement
    reference_v = np.gradient(base_pose, dt, axis=0)
    reference_a = np.gradient(reference_v, dt, axis=0)

    def in_body(world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return cos * world[:, 0] + sin * world[:, 1], -sin * world[:, 0] + cos * world[:, 1]

    (vx0, vy0), (ax0, ay0) = in_body(reference_v), in_body(reference_a)
    vx, vy = body_x(gradient), body_y(gradient)
    ax, ay = body_x(gradient @ gradient), body_y(gradient @ gradient)
    speed_limit, acceleration_limit = REFERENCE_BASE_VELOCITY[:2], COMMAND_BASE_ACCELERATION[:2]
    rim = WHEEL_SPEED_LIMIT * MECANUM_RADIUS - MECANUM_LX_LY * np.abs(reference_v[:, 2])

    pinned = np.zeros(num_frames, dtype=bool)
    pinned[:PINNED_FRAMES] = True
    pinned[num_frames - max(int(round(settings.hold * fps)), PINNED_FRAMES) :] = True
    shift_bound = np.where(pinned, 0.0, settings.max_shift / np.sqrt(2.0))

    size = 2 * num_frames
    empty = sp.csr_matrix((num_frames, num_frames))
    acceleration_xy = sp.vstack([sp.hstack([acceleration_op, empty]), sp.hstack([empty, acceleration_op])])
    jerk_xy = sp.block_diag([gradient, gradient]) @ acceleration_xy
    hessian = (
        acceleration_xy.T @ acceleration_xy
        + settings.jerk_time**2 * (jerk_xy.T @ jerk_xy)
        + (4.0 / settings.tau**4) * sp.identity(size)
    )
    objective = sp.block_diag([2.0 * hessian, 2.0 * SLACK_WEIGHT * sp.identity(windows)], format="csc")

    def without_slack(matrix: sp.spmatrix) -> sp.spmatrix:
        return sp.hstack([matrix, sp.csr_matrix((matrix.shape[0], windows))])

    unbounded = np.full(num_frames, np.inf)
    # a path that is already beyond a limit somewhere may stay as far beyond it there
    rows = [
        (sp.identity(size), -np.tile(shift_bound, 2), np.tile(shift_bound, 2)),
        (vx, -speed_limit[0] - vx0, speed_limit[0] - vx0),
        (vy, -speed_limit[1] - vy0, speed_limit[1] - vy0),
        (ax, np.minimum(-acceleration_limit[0], ax0) - ax0, np.maximum(acceleration_limit[0], ax0) - ax0),
        (ay, np.minimum(-acceleration_limit[1], ay0) - ay0, np.maximum(acceleration_limit[1], ay0) - ay0),
        # mecanum wheels: |vx| + |vy| + (Lx + Ly) |wz| within the rim speed
        *((sx * vx + sy * vy, -unbounded, rim - (sx * vx0 + sy * vy0)) for sx in (1, -1) for sy in (1, -1)),
    ]
    fixed_matrix = sp.vstack(
        [without_slack(matrix) for matrix, _, _ in rows]
        + [sp.hstack([sp.csr_matrix((windows, size)), sp.identity(windows)])]
    )
    fixed_lower = np.concatenate([lower for _, lower, _ in rows] + [np.zeros(windows)])
    fixed_upper = np.concatenate([upper for _, _, upper in rows] + [np.full(windows, np.inf)])
    margin_matrix = sp.vstack([sp.hstack([distance, sp.identity(windows)]) for distance in edge_distance])
    constraints = sp.vstack([fixed_matrix, margin_matrix], format="csc")

    def exact_distances(pose: np.ndarray) -> np.ndarray:
        return support_edge_distances(support_zmp(model, fps, joint_pos, pose), SUPPORT_POLYGON)  # (W, E)

    def modelled_distances(shift: np.ndarray) -> np.ndarray:
        return np.stack([distance @ shift for distance in edge_distance], axis=1)  # (W, E)

    shift, pose = np.zeros(size), base_pose.copy()
    distances = exact_distances(base_pose)
    programs = [{"iteration": 0, "min_margin_cm": round(float(100 * distances.min()), 2)}]
    for iteration in range(1, settings.iterations + 1):
        if distances.min() >= settings.margin - MARGIN_TOLERANCE:
            break
        # the exact distances at the current path, less what the model says the current displacement gave
        residual = distances - modelled_distances(shift)
        lower = np.concatenate([fixed_lower, (settings.margin + SOLVER_PAD - residual).T.ravel()])
        upper = np.concatenate([fixed_upper, np.full(windows * len(normals), np.inf)])
        solver = osqp.OSQP()
        solver.setup(
            objective,
            np.zeros(size + windows),
            constraints,
            lower,
            upper,
            verbose=False,
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=200000,
            polishing=True,
        )
        result = solver.solve()
        if result.x is None or "solved" not in result.info.status:
            programs.append({"iteration": iteration, "status": result.info.status})
            break
        shift, slack = result.x[:size], result.x[size:]
        pose = base_pose.copy()
        pose[:, 0] += shift[:num_frames]
        pose[:, 1] += shift[num_frames:]
        distances = exact_distances(pose)
        programs.append(
            {
                "iteration": iteration,
                "status": result.info.status,
                "min_margin_cm": round(float(100 * distances.min()), 3),
                "model_error_mm": round(
                    float(1000 * np.abs(distances - residual - modelled_distances(shift)).max()), 3
                ),
                "max_slack_cm": round(float(100 * slack.max()), 3),
            }
        )

    displacement = np.linalg.norm(pose[:, :2] - base_pose[:, :2], axis=1)
    velocity = np.gradient(pose, dt, axis=0)
    acceleration = np.gradient(velocity, dt, axis=0)
    report = {
        "margin_m": settings.margin,
        "tau_s": settings.tau,
        "jerk_time_s": settings.jerk_time,
        "hold_s": settings.hold,
        "max_shift_m": settings.max_shift,
        "iterations": programs,
        "reached": bool(distances.min() >= settings.margin - MARGIN_TOLERANCE),
        "min_margin_cm": round(float(100 * distances.min()), 2),
        "max_displacement_cm": round(float(100 * displacement.max()), 2),
        "max_displacement_at_s": round(float(displacement.argmax() * dt), 2),
        "time_displaced_over_1cm_s": round(float((displacement > 0.01).sum() * dt), 2),
        "peak_added_acceleration_m_s2": round(float(np.abs(acceleration[:, :2] - reference_a[:, :2]).max()), 2),
        "peak_acceleration_m_s2": round(float(np.abs(acceleration[:, :2]).max()), 2),
        "reference_peak_acceleration_m_s2": round(float(np.abs(reference_a[:, :2]).max()), 2),
        "peak_speed_m_s": round(float(np.abs(velocity[:, :2]).max()), 3),
    }
    return pose, report


def shortfall_warning(report: dict) -> list[str]:
    """The ``warning [support_shaping]: ...`` line of a :func:`shape_base` report that did not reach its margin (the
    limits left no path that keeps it), none otherwise. A block without ``reached`` (stage off) warns of nothing."""
    if report.get("reached", True):
        return []
    last = report["iterations"][-1]
    return [
        f"warning [support_shaping]: the ZMP margin of the shaped base path is {report['min_margin_cm']} cm, not the"
        f" {100 * report['margin_m']:g} cm asked for: the base's speed, acceleration and displacement limits do not"
        f" leave it (program {last['iteration']}: {last.get('status', 'not solved')}, slack"
        f" {last.get('max_slack_cm', 'n/a')} cm)."
    ]


def add_arguments(parser: argparse.ArgumentParser, prefix: str = "") -> None:
    """The settings as options ``--<prefix>margin`` ...; :func:`settings_from` reads them back."""
    defaults = SupportShapingSettings()
    parser.add_argument(f"--{prefix}margin", type=float, default=defaults.margin, help="ZMP margin to keep [m].")
    parser.add_argument(
        f"--{prefix}tau",
        type=float,
        default=defaults.tau,
        help="Time constant of the base's return to its path [s]; shorter keeps it closer and accelerates more.",
    )
    parser.add_argument(
        f"--{prefix}jerk-time", type=float, default=defaults.jerk_time, help="Smoothing of the added acceleration [s]."
    )
    parser.add_argument(
        f"--{prefix}max-shift", type=float, default=defaults.max_shift, help="Largest displacement from the path [m]."
    )
    parser.add_argument(
        f"--{prefix}hold", type=float, default=defaults.hold, help="No displacement over the last seconds [s]."
    )


def settings_from(args: argparse.Namespace, prefix: str = "") -> SupportShapingSettings:
    """The settings of options added by :func:`add_arguments` with the same ``prefix``."""
    name = prefix.replace("-", "_")
    values = {key: getattr(args, f"{name}{key}") for key in ("margin", "tau", "jerk_time", "max_shift", "hold")}
    for key, value in values.items():
        if not value > 0.0:
            raise SystemExit(f"error: --{prefix}{key.replace('_', '-')} must be positive, got {value}")
    return SupportShapingSettings(**values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion", type=Path, help="Motion file to shape (retarget_dance.py output).")
    parser.add_argument("output", type=Path, help="Motion file to write.")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=None,
        help="Robot description (default: the copy of the hardware version the motion names in its metadata, Model M"
        " v1.2 for a motion that names none).",
    )
    add_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings_from(args)
    fps, joint_pos, base_pose, metadata = read_motion(args.motion)
    urdf = motion_urdf(metadata, args.urdf)
    pose, report = shape_base(fps, joint_pos, base_pose, settings, urdf)
    # the stored check describes the path before; write_motion takes it again on the shaped one
    metadata = {k: v for k, v in metadata.items() if k != "feasibility"}
    metadata["support_shaping"] = {"enabled": True, "source": args.motion.name, **report}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    feasibility = write_motion(args.output, fps, joint_pos, pose, metadata, urdf=urdf)
    print(f"wrote {args.output}")
    print(json.dumps({"support_shaping": report, "support": feasibility["support"]}, indent=1))
    for line in verdict_messages(feasibility):
        print(line)
    for line in shortfall_warning(report):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
