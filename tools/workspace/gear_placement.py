# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Choose where the gear base goes and how widely it is randomized, for the RB-Y1 gear assembly task.

Isaac Lab's gear assembly examples randomize the gear base by x +-10 cm, y +-25 cm, z +-10 cm and
+-30 deg of yaw. The RB-Y1 right arm, holding the gripper straight down, cannot cover that box: the
wrist joints run into their limits at its corners. This script scales the example ranges by a factor
``s`` and, for each ``s``, searches the base centre (x, y, z), its yaw and the grasp direction (the
wrist turned +-90 deg against the gear) for the placement where the most randomized resets are smooth:
the wrist reaches both the grasp at reset and the seated gear with every arm joint ``--joint_margin``
inside its limits and the arm and gripper ``--clearance`` away from the body
(:func:`gear_workspace.check_cells`). It reports the largest ``s`` whose best placement reaches every
sample and keeps ``--smooth`` of them smooth, with the joint 6 margin at reset (the wrist turns the
gripper about the gear shaft, which the policy does freely) and the arm posture above the seated gear
at the centre, where the reset inverse kinematics starts.

Samples follow the task's reset: base pose uniform in the ranges, a gear type at random, the held gear
2 cm around and 5.75-7.75 cm above its shaft.

.. code-block:: bash

    uv run --extra isaacsim python tools/workspace/gear_placement.py --output /tmp/gear_placement.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reach_bank import ARM_JOINT_NAMES, ASSET_DIR, load_urdf  # noqa: E402
from gear_workspace import check_cells  # noqa: E402

EXAMPLE_RANGES = {"x": 0.10, "y": 0.25, "z": 0.10, "yaw": 30.0}
"""Half widths of the gear base randomization of Isaac Lab's gear assembly examples [m, deg]."""

GEAR_SHAFT_OFFSETS = (0.076125, 0.030375, -0.045375)
"""Shaft positions along the gear base x axis [m] (Isaac Lab's ``GearAssemblyEnvCfg``)."""

GEAR_GRASP_HEIGHT = 0.2926
"""Height of ``link_right_arm_6`` above the gear origin when grasping [m] (the task's ``GEAR_GRASP_HEIGHT``)."""

HELD_GEAR_RANGE = {"xy": 0.02, "z": (0.0575, 0.0775)}
"""Offset of the held gear from its seated pose at reset [m] (the task's ``gear_pos_range``)."""


def sample_wrist_poses(centre, ranges, grasp_deg, count, seed):
    """Wrist poses (x, y, z, yaw) for the reset grasp and the seated gear of ``count`` random placements."""
    rng = np.random.default_rng(seed)
    x, y, z, yaw_deg = centre
    base = np.stack(
        [
            x + rng.uniform(-ranges["x"], ranges["x"], count),
            y + rng.uniform(-ranges["y"], ranges["y"], count),
            z + rng.uniform(-ranges["z"], ranges["z"], count),
        ],
        axis=1,
    )
    yaw = np.radians(yaw_deg + rng.uniform(-ranges["yaw"], ranges["yaw"], count))
    offset = np.array(GEAR_SHAFT_OFFSETS)[rng.integers(0, 3, count)]
    shaft = base + np.stack([np.cos(yaw) * offset, np.sin(yaw) * offset, np.zeros(count)], axis=1)
    held = shaft + np.stack(
        [
            rng.uniform(-HELD_GEAR_RANGE["xy"], HELD_GEAR_RANGE["xy"], count),
            rng.uniform(-HELD_GEAR_RANGE["xy"], HELD_GEAR_RANGE["xy"], count),
            rng.uniform(*HELD_GEAR_RANGE["z"], count),
        ],
        axis=1,
    )
    wrist_yaw = yaw + math.radians(grasp_deg)
    lift = np.array([0.0, 0.0, GEAR_GRASP_HEIGHT])
    reset = np.column_stack([held + lift, wrist_yaw])
    seated = np.column_stack([shaft + lift, wrist_yaw])
    return reset, seated


def solve(cells: np.ndarray, args, urdf: Path, pool) -> dict[str, np.ndarray]:
    """Check wrist poses in parallel. Returns per pose: reached, smooth, joint margins and joint positions."""
    # neighbouring poses in one job, so each solution seeds the next
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    chunks = [chunk for chunk in np.array_split(order, max(1, args.num_workers * 2)) if len(chunk)]
    results = pool.map(check_cells, [([tuple(cells[i]) for i in chunk], args, urdf) for chunk in chunks])
    smooth = np.zeros(len(cells), dtype=bool)
    q = np.full((len(cells), 7), np.nan)
    for chunk, rows in zip(chunks, results, strict=True):
        for i, row in zip(chunk, rows, strict=True):
            smooth[i], q[i] = row[0], row[4]
    return {"reached": ~np.isnan(q[:, 0]), "smooth": smooth, "q": q}


def evaluate(centre, ranges, grasp_deg, count, seed, args, urdf, pool, limits) -> dict:
    """Share of placements whose reset grasp and seated gear are reached and smooth, and the joint margins."""
    reset, seated = sample_wrist_poses(centre, ranges, grasp_deg, count, seed)
    result = solve(np.concatenate([reset, seated]), args, urdf, pool)
    reached = result["reached"].reshape(2, count).all(axis=0)
    smooth = result["smooth"].reshape(2, count).all(axis=0)
    q_reset = result["q"][:count][reached]
    margin = np.minimum(q_reset - limits[0], limits[1] - q_reset)
    return {
        "reached": float(reached.mean()),
        "smooth": float(smooth.mean()),
        "reset_margin_min": np.nanmin(margin, axis=0).round(3).tolist() if len(margin) else None,
        "wrist_margin_p1": float(np.nanpercentile(margin[:, 6], 1)) if len(margin) else -1.0,
    }


def work_pose(centre, grasp_deg, args, urdf) -> list[float]:
    """Arm posture holding the gripper 5 cm above the seated gear of mean shaft offset at the centre."""
    x, y, z, yaw_deg = centre
    yaw = math.radians(yaw_deg)
    offset = float(np.mean(GEAR_SHAFT_OFFSETS))
    cell = (
        x + math.cos(yaw) * offset,
        y + math.sin(yaw) * offset,
        z + GEAR_GRASP_HEIGHT + 0.05,
        yaw + math.radians(grasp_deg),
    )
    row = check_cells(([cell], args, urdf))[0]
    return [round(float(v), 3) for v in row[4]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["a", "m"], default="a")
    parser.add_argument("--torso", choices=["zero", "ready"], default="zero")
    parser.add_argument("--left_arm", choices=["zero", "work"], default="zero")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    parser.add_argument("--x", type=float, nargs="+", default=[0.30, 0.35, 0.40])
    parser.add_argument("--y", type=float, nargs="+", default=[-0.40, -0.35, -0.30, -0.25, -0.20])
    parser.add_argument("--z", type=float, nargs="+", default=[0.80, 0.85, 0.90, 0.95], help="Base heights [m].")
    parser.add_argument("--yaw", type=float, nargs="+", default=[15.0, 30.0, 45.0, 60.0], help="Base yaws [deg].")
    parser.add_argument("--grasps", type=float, nargs="+", default=[90.0, -90.0], help="Wrist yaw on the gear.")
    parser.add_argument("--search_samples", type=int, default=150, help="Placements per candidate in the search.")
    parser.add_argument("--verify_samples", type=int, default=2000, help="Placements to verify the best candidate.")
    parser.add_argument("--reached", type=float, default=0.995, help="Required share of reached placements.")
    parser.add_argument("--smooth", type=float, default=0.99, help="Required share of smooth placements.")
    parser.add_argument("--wrist_margin", type=float, default=0.7, help="Preferred joint 6 margin at reset [rad].")
    parser.add_argument("--joint_margin", type=float, default=0.15, help="Distance kept from joint limits [rad].")
    parser.add_argument("--clearance", type=float, default=0.03, help="Clearance to the body [m].")
    parser.add_argument("--grasp_height", type=float, default=0.290, help="See gear_workspace.py [m].")
    parser.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--output", type=Path, required=True, help="Output JSON with every verified scale.")
    args = parser.parse_args()

    urdf = ASSET_DIR / "urdf" / f"rby1_{args.model}_v1.2.urdf"
    model, _ = load_urdf(urdf)
    idx = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINT_NAMES]
    limits = (model.lowerPositionLimit[idx], model.upperPositionLimit[idx])
    candidates = list(itertools.product(args.x, args.y, args.z, args.yaw))
    report = {"settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "scales": []}
    start = time.time()
    with multiprocessing.Pool(args.num_workers) as pool:
        for scale in sorted(args.scales):
            ranges = {key: value * scale for key, value in EXAMPLE_RANGES.items()}
            best = None
            for centre, grasp in itertools.product(candidates, args.grasps):
                result = evaluate(centre, ranges, grasp, args.search_samples, 0, args, urdf, pool, limits)
                # most smooth placements first, then the wrist kept off its limits
                key = (result["smooth"], min(result["wrist_margin_p1"], args.wrist_margin))
                if best is None or key > best[0]:
                    best = (key, centre, grasp)
            _, centre, grasp = best
            verified = evaluate(centre, ranges, grasp, args.verify_samples, 1, args, urdf, pool, limits)
            passed = verified["reached"] >= args.reached and verified["smooth"] >= args.smooth
            entry = {
                "scale": scale,
                "ranges": {k: round(v, 4) for k, v in ranges.items()},
                "centre": {"x": centre[0], "y": centre[1], "z": centre[2], "yaw_deg": centre[3]},
                "grasp_deg": grasp,
                **verified,
                "passed": passed,
                "arm_work_pose": work_pose(centre, grasp, args, urdf),
            }
            report["scales"].append(entry)
            print(
                f"[scale {scale:.2f}] ranges x/y/z +-{ranges['x'] * 100:.1f}/{ranges['y'] * 100:.1f}/"
                f"{ranges['z'] * 100:.1f} cm, yaw +-{ranges['yaw']:.0f} deg: centre {centre}, grasp {grasp:+.0f} deg,"
                f" reached {verified['reached'] * 100:.1f} %, smooth {verified['smooth'] * 100:.1f} %, joint 6 margin"
                f" p1 {verified['wrist_margin_p1']:.2f} rad, {'PASS' if passed else 'fail'}"
                f" ({time.time() - start:.0f} s)"
            )
    passing = [entry for entry in report["scales"] if entry["passed"]]
    report["chosen"] = max(passing, key=lambda entry: entry["scale"]) if passing else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1))
    print(f"chosen: {json.dumps(report['chosen'])}\n  wrote {args.output}")


if __name__ == "__main__":
    main()
