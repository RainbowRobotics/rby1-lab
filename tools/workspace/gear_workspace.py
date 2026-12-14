# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Map where the RB-Y1 right arm can hold a gear straight down over a table, for the gear assembly task.

The gear assembly task grasps a gear from above and lowers it onto a shaft, so the RB gripper points
straight down and its fingers close across the gear. This script solves the inverse kinematics of
``link_right_arm_6`` for a grid of wrist positions and wrist yaw angles with the tool axis vertical,
and keeps a solution when

* every arm joint stays ``--joint_margin`` inside its limits,
* the arm capsules of the robot's own collision model, a capsule around the gripper and a sphere
  around the head keep ``--clearance`` from the torso, the other arm and the head, and
* no arm link reaches below the table top plus ``--clearance``. The table top is where the gear base
  stands when the gear is seated: ``--grasp_height`` below the wrist.

Solutions are searched from several start postures and the one closest to the previous grid cell is
preferred, so neighbouring cells share an arm configuration. The result is a table of reachable
(x, y, z, yaw) cells, a summary per table height and the posture at the centre of the best box.

.. code-block:: bash

    uv run --extra isaacsim python tools/workspace/gear_workspace.py --model a --torso ready
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reach_bank import (  # noqa: E402
    ARM_JOINT_NAMES,
    ASSET_DIR,
    EE_LINK_NAME,
    GRIPPER_CAPSULE,
    HEAD_SPHERE,
    LEFT_ARM_WORK_POSE,
    RIGHT_ARM_WORK_POSE,
    TORSO_READY_POSE,
    load_urdf,
    segment_distance,
)

TABLE_EXEMPT_LINKS = ("link_right_arm_5", "link_right_arm_6")
"""Links not checked against the table: the URDF capsule of link 5 reaches 0.27 m below the wrist and wraps
the gripper, which is meant to come down to the gear."""

SEED_POSTURES = (
    RIGHT_ARM_WORK_POSE,
    (0.0, -0.3, 0.0, -1.9, 0.0, 0.6, 0.0),
    (-0.4, -0.3, 0.3, -1.6, 0.3, 0.8, 0.0),
    (0.3, -0.5, -0.3, -2.0, -0.3, 1.0, 0.0),
)
"""Arm start postures for the IK search [rad]."""


def solve_ik(model, data, q0, arm_idx_q, arm_idx_v, ee_frame, target: pin.SE3, iterations=150, damping=1e-3):
    """Damped least squares IK of the arm joints only. Returns the joint positions and the final error."""
    q = q0.copy()
    lower, upper = model.lowerPositionLimit[arm_idx_q], model.upperPositionLimit[arm_idx_q]
    for _ in range(iterations):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacement(model, data, ee_frame)
        current = data.oMf[ee_frame]
        error = pin.log6(current.actInv(target)).vector
        if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
            break
        jacobian = pin.computeFrameJacobian(model, data, q, ee_frame, pin.LOCAL)[:, arm_idx_v]
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
        q[arm_idx_q] = np.clip(q[arm_idx_q] + step, lower, upper)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacement(model, data, ee_frame)
    error = pin.log6(data.oMf[ee_frame].actInv(target)).vector
    return q, float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))


def check_cells(job):
    """Solve and check a list of (x, y, z, yaw) cells. Returns per cell: ok flag, joint margin, clearance, q."""
    cells, args, urdf_path = job
    model, capsules = load_urdf(urdf_path)
    data = model.createData()
    q_fixed = pin.neutral(model)
    torso = TORSO_READY_POSE if args.torso == "ready" else {}
    left_arm = LEFT_ARM_WORK_POSE if args.left_arm == "work" else {}
    for name, value in {**torso, **left_arm}.items():
        q_fixed[model.joints[model.getJointId(name)].idx_q] = value
    arm_idx_q = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINT_NAMES]
    arm_idx_v = [model.joints[model.getJointId(name)].idx_v for name in ARM_JOINT_NAMES]
    ee_frame = model.getFrameId(EE_LINK_NAME)
    lower, upper = model.lowerPositionLimit[arm_idx_q], model.upperPositionLimit[arm_idx_q]

    arm_links = [name for name in capsules if name.startswith("link_right_arm_")]
    pin.forwardKinematics(model, data, q_fixed)
    pin.updateFramePlacements(model, data)
    obstacles = []
    for name, capsule in capsules.items():
        if name in arm_links:
            continue
        placement = data.oMf[model.getFrameId(name)]
        obstacles.append(
            {**capsule, "name": name, "p0": placement.act(capsule["p0"]), "p1": placement.act(capsule["p1"])}
        )
    head = data.oMf[model.getFrameId(HEAD_SPHERE["link"])].act(np.array(HEAD_SPHERE["center"]))
    pairs = [
        (link, obstacle)
        for link in arm_links
        for obstacle in obstacles
        if (capsules[link]["coltype"] & obstacle["colaffinity"])
        or (obstacle["coltype"] & capsules[link]["colaffinity"])
    ]
    # the gripper capsule is checked against every torso, head and other-arm obstacle
    gripper_pairs = [obstacle for obstacle in obstacles if not obstacle["name"].startswith("link_right_arm_")]

    results = []
    previous = None
    for x, y, z, yaw in cells:
        # tool axis (-z of link_right_arm_6) straight down, fingers closing along the rotated x axis
        rotation = Rotation.from_euler("z", yaw).as_matrix()
        target = pin.SE3(rotation, np.array([x, y, z]))
        seeds = ([previous] if previous is not None else []) + [np.array(seed) for seed in SEED_POSTURES]
        best = None
        for seed in seeds:
            q0 = q_fixed.copy()
            q0[arm_idx_q] = seed
            q, position_error, rotation_error = solve_ik(model, data, q0, arm_idx_q, arm_idx_v, ee_frame, target)
            if position_error > 1e-3 or rotation_error > math.radians(1.0):
                continue
            q_arm = q[arm_idx_q]
            margin = float(np.min(np.minimum(q_arm - lower, upper - q_arm)))
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacements(model, data)
            clearance = np.inf
            lowest = np.inf
            ends = {}
            for link in arm_links:
                placement = data.oMf[model.getFrameId(link)]
                p0, p1 = placement.act(capsules[link]["p0"]), placement.act(capsules[link]["p1"])
                ends[link] = (p0, p1)
                radius = capsules[link]["radius"]
                clearance = min(clearance, float(segment_distance(p0, p1, head, head)) - radius - HEAD_SPHERE["radius"])
                # the wrist capsules (link 5 covers the gripper) are meant to come down to the gear
                if link not in TABLE_EXEMPT_LINKS:
                    lowest = min(lowest, min(p0[2], p1[2]) - radius)
            for link, obstacle in pairs:
                p0, p1 = ends[link]
                distance = segment_distance(p0, p1, obstacle["p0"], obstacle["p1"])
                clearance = min(clearance, float(distance) - capsules[link]["radius"] - obstacle["radius"])
            placement = data.oMf[ee_frame]
            g0, g1 = placement.act(np.array(GRIPPER_CAPSULE["p0"])), placement.act(np.array(GRIPPER_CAPSULE["p1"]))
            for obstacle in gripper_pairs:
                distance = segment_distance(g0, g1, obstacle["p0"], obstacle["p1"])
                clearance = min(clearance, float(distance) - GRIPPER_CAPSULE["radius"] - obstacle["radius"])
            clearance = min(
                clearance,
                float(segment_distance(g0, g1, head, head)) - GRIPPER_CAPSULE["radius"] - HEAD_SPHERE["radius"],
            )
            table_top = z - args.grasp_height
            table_clearance = lowest - table_top
            score = min(margin - args.joint_margin, clearance - args.clearance, table_clearance - args.clearance)
            jump = np.linalg.norm(q_arm - previous) if previous is not None else 0.0
            if best is None or (score >= 0.0, -jump) > (best[0] >= 0.0, -best[5]):
                best = (score, margin, clearance, table_clearance, q_arm, jump)
        if best is None:
            results.append((False, np.nan, np.nan, np.nan, np.full(7, np.nan)))
            continue
        score, margin, clearance, table_clearance, q_arm, _ = best
        ok = score >= 0.0
        if ok:
            previous = q_arm
        results.append((ok, margin, clearance, table_clearance, q_arm))
    return results


def flip_half_turns(cells, ok, margin, clearance, table_clearance, q, flipped, urdf_path, joint_margin) -> None:
    """Fill each cell with the solution of the cell half a turn away in wrist yaw, turned by joint 6, if better.

    Joint 6 turns about the tool axis and the collision model around the wrist (the link 5 capsule, the gripper
    capsule) lies on that axis, so the turned solution keeps every clearance; only the joint 6 margin changes.
    """
    model, capsules = load_urdf(urdf_path)
    tool_axis = model.joints[model.getJointId(ARM_JOINT_NAMES[-1])].shortname()
    if tool_axis != "JointModelRZ" or any(name == EE_LINK_NAME for name in capsules):
        raise RuntimeError("The half-turn symmetry needs joint 6 about the tool axis and no capsule on its link.")
    arm_idx_q = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINT_NAMES]
    arm_lower, arm_upper = model.lowerPositionLimit[arm_idx_q], model.upperPositionLimit[arm_idx_q]
    lower, upper = arm_lower[-1], arm_upper[-1]
    keys = {tuple(np.round([*cell[:3], math.degrees(cell[3]) % 360.0], 4)): i for i, cell in enumerate(cells)}
    source_ok = ok.copy()
    for i in np.nonzero(source_ok)[0]:
        x, y, z, yaw = cells[i]
        j = keys.get(tuple(np.round([x, y, z, (math.degrees(yaw) + 180.0) % 360.0], 4)))
        if j is None:
            continue
        q6 = q[i, -1] - math.pi if q[i, -1] > 0.0 else q[i, -1] + math.pi
        if not lower <= q6 <= upper:
            continue
        turned = np.concatenate((q[i, :-1], [q6]))
        turned_margin = float(np.min(np.minimum(turned - arm_lower, arm_upper - turned)))
        if turned_margin < joint_margin or (ok[j] and turned_margin <= margin[j]):
            continue
        ok[j], margin[j], clearance[j], table_clearance[j] = True, turned_margin, clearance[i], table_clearance[i]
        q[j] = turned
        flipped[j] = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["a", "m"], default="a")
    parser.add_argument("--torso", choices=["zero", "ready"], default="zero", help="Torso posture held still.")
    parser.add_argument(
        "--left_arm",
        choices=["zero", "work"],
        default="zero",
        help="Left arm posture held still: hanging at zero (the gear task) or the reach tasks' work pose.",
    )
    parser.add_argument("--x", type=float, nargs=3, default=[0.25, 0.70, 0.05], metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--y", type=float, nargs=3, default=[-0.60, 0.10, 0.05], metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--z", type=float, nargs=3, default=[0.90, 1.40, 0.05], metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--yaw_step", type=float, default=15.0, help="Wrist yaw grid step [deg].")
    parser.add_argument(
        "--grasp_height",
        type=float,
        default=0.290,
        help="Height of link_right_arm_6 above the table top when the gear is seated [m]: fingertips 28 mm"
        " above the gear base origin, on the gear hub.",
    )
    parser.add_argument("--joint_margin", type=float, default=0.15, help="Distance kept from joint limits [rad].")
    parser.add_argument(
        "--symmetric_gripper",
        action="store_true",
        help="Also use each solution turned half a turn about the tool axis (wrist joint 6 +-pi): the two fingers"
        " are alike, and joint 6 turns about the tool axis, so the other joints and every clearance stay the same.",
    )
    parser.add_argument("--clearance", type=float, default=0.03, help="Clearance to the body and the table [m].")
    parser.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--output", type=Path, required=True, help="Output npz with every checked cell.")
    args = parser.parse_args()

    urdf_path = ASSET_DIR / "urdf" / f"rby1_{args.model}_v1.2.urdf"
    xs = np.arange(args.x[0], args.x[1] + 1e-9, args.x[2])
    ys = np.arange(args.y[0], args.y[1] + 1e-9, args.y[2])
    zs = np.arange(args.z[0], args.z[1] + 1e-9, args.z[2])
    yaws = np.radians(np.arange(-180.0, 180.0, args.yaw_step))
    # one job per (x, yaw) column; cells within a job are ordered so neighbours follow each other
    jobs = []
    for yaw in yaws:
        for x in xs:
            cells = [
                (x, y, z, yaw) for z in zs for y in (ys if int(round((z - zs[0]) / args.z[2])) % 2 == 0 else ys[::-1])
            ]
            jobs.append((cells, args, urdf_path))
    start = time.time()
    with multiprocessing.Pool(args.num_workers) as pool:
        results = pool.map(check_cells, jobs)
    cells = np.array([cell for job in jobs for cell in job[0]])
    flat = [result for job_results in results for result in job_results]
    ok = np.array([r[0] for r in flat])
    margin = np.array([r[1] for r in flat])
    clearance = np.array([r[2] for r in flat])
    table_clearance = np.array([r[3] for r in flat])
    q = np.array([r[4] for r in flat])
    flipped = np.zeros(len(cells), dtype=bool)
    if args.symmetric_gripper:
        flip_half_turns(cells, ok, margin, clearance, table_clearance, q, flipped, urdf_path, args.joint_margin)
    print(f"[gear workspace] {len(cells)} cells, {ok.sum()} reachable, {time.time() - start:.0f} s, torso {args.torso}")

    # per wrist height: which (x, y) cells are reachable for every yaw in a window
    yaw_deg = np.degrees(cells[:, 3])
    print("reachable fraction of yaw angles per wrist height and position (rows y low->high, columns x low->high):")
    for z in zs:
        sel = np.isclose(cells[:, 2], z)
        grid = np.zeros((len(ys), len(xs)))
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                cell = sel & np.isclose(cells[:, 1], y) & np.isclose(cells[:, 0], x)
                grid[i, j] = ok[cell].mean() if cell.any() else 0.0
        rows = "  ".join("".join(" .:-=+*#%@"[min(9, int(v * 9.999))] for v in row) for row in grid)
        print(f"  arm_6 z {z:.2f} (table {z - args.grasp_height:.2f}): {rows}")
    print("reachable cells per wrist yaw [deg]:")
    print("  " + "  ".join(f"{int(y)}:{int(ok[np.isclose(yaw_deg, y)].sum())}" for y in np.degrees(yaws)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        cells=cells,
        ok=ok,
        joint_margin=margin,
        clearance=clearance,
        table_clearance=table_clearance,
        joint_position=q,
        flipped=flipped,
        metadata=json.dumps({**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}),
    )
    print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
