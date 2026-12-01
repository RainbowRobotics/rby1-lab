# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build a bank of reachable, self-collision-free tool poses for the RB-Y1 right arm.

The commanded point is the tool centre point of the RB gripper (``--tool fingertip``, the default: the
midpoint of the closed fingertips, 0.2616 m along the tool axis of ``link_right_arm_6``) or the wrist link's
origin (``--tool wrist``). Its orientation is the wrist link's in both cases.

The reachable set of the arm is a shell around the shoulder, which an axis-aligned command box
covers poorly. This script samples the set directly: arm joint positions are drawn uniformly inside
the joint limits the reach environment may command, so every pose in the bank is reachable by
construction. The limits are the reference URDF's, narrowed to the ranges the robot's core enforces
(``urdf/core_joint_limits.json``, as for the dance tools and the USD assets). A sample is kept when

* the tool point is inside a region in front of the robot,
* the wrist orientation is within a cone around the nominal work orientation, and
* every link pair that the robot's own collision model checks keeps a clearance. The pairs and
  capsules come from the ``coltype``/``colaffinity`` attributes of the reference URDF, which is the
  model the robot controller uses. With the gripper, a capsule around it is checked like an arm link.

Joint positions are also kept within a range of the work pose. A pose that is only reachable with
the elbow or the wrist flipped is of no use to a policy that maps poses to joint positions
continuously, and reaching it would take the arm through a long reconfiguration.

The kept samples are thinned to a fixed number per position voxel, so targets drawn from the bank
are spread evenly over the workspace. The bank also stores the voxel occupancy grid; the deployment
runtime uses it to reject targets outside the trained workspace.

The bank is computed with the torso at the ready pose and the left arm at the work pose. The reach
tasks leave both at zero instead, which moves the wrist by 3.5 mm; the deployment runtime tests
that the two postures agree to within 1 cm and monitors the link distances of the posture it runs in.

.. code-block:: bash

    uv run --extra isaacsim python tools/workspace/build_reach_bank.py --model m
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

# one reader of the core's ranges for every tool that loads the URDF
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dance"))
from motion_io import core_joint_limits  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = PROJECT_ROOT / "src" / "rby1_lab" / "assets" / "data" / "robots" / "rby1"

ARM_JOINT_NAMES = [f"right_arm_{index}" for index in range(7)]
EE_LINK_NAME = "link_right_arm_6"
"""Wrist link the tool is mounted on; its frame carries the tool offsets below."""

FINGERTIP_DEPTH = 0.2616
"""Distance of the RB gripper fingertips below ``link_right_arm_6`` along the tool axis [m]: the tool mount
(0.1261) plus the finger mesh bottom (0.1355 below ``ee_right``). Must match
``rby1_lab.assets.robots.RBY1_GRIPPER_TCP_OFFSET``."""

GRIPPER_CAPSULE = {"p0": (0.0, 0.0, -0.05), "p1": (0.0, 0.0, -0.20), "radius": 0.065}
"""Capsule around the gripper body and the closed fingers in the ``link_right_arm_6`` frame [m]."""

TOOLS = {
    "fingertip": {"offset": (0.0, 0.0, -FINGERTIP_DEPTH), "region": (0.15, 0.80, -0.85, 0.15, 0.60, 1.55)},
    "wrist": {"offset": (0.0, 0.0, 0.0), "region": (0.10, 0.60, -0.70, 0.10, 0.80, 1.60)},
}
"""Commanded point in the ``link_right_arm_6`` frame [m] and the default region of its position in the base
frame [m] (x0, x1, y0, y1, z0, z1), per tool. The fingertip region is the wrist region moved along the
nominal tool axis and widened by its spread. With the fingertip tool the gripper is mounted and checked."""

TORSO_READY_POSE = {"torso_1": 0.1, "torso_2": -0.2, "torso_3": 0.1}
LEFT_ARM_WORK_POSE = {
    "left_arm_0": 0.0,
    "left_arm_1": 0.32,
    "left_arm_2": -0.25,
    "left_arm_3": -1.87,
    "left_arm_4": 0.15,
    "left_arm_5": 1.30,
    "left_arm_6": 0.34,
}
"""Poses of the joints the reach tasks hold still [rad]. Must match ``rby1_lab.assets.robots``."""

RIGHT_ARM_WORK_POSE = (0.0, -0.32, 0.25, -1.87, -0.15, 1.30, -0.34)
"""Work pose of the sampled arm [rad]. Must match ``rby1_lab.assets.robots``."""

NOMINAL_RPY = (0.0, -0.5, 0.0)
"""Nominal wrist orientation in the base frame: tool axis tilted 0.5 rad forward from straight down."""

HEAD_SPHERE = {"link": "link_head_1", "center": (0.03, 0.0, 0.04), "radius": 0.14}
"""Conservative sphere around the head, which has no collision geometry in the URDF."""


def apply_core_joint_limits(model: pin.Model, urdf_path: Path) -> pin.Model:
    """Narrow the model's joint ranges to those the robot's core enforces, in place, and return the model.

    The reference URDF is newer than the robot's core and wider than it on some joints (``right_arm_6``,
    ``torso_5``, the head); a pose drawn from the wider range could be one the robot refuses. The ranges come
    from ``urdf/core_joint_limits.json`` next to the URDF, the same file and rule as
    ``tools/dance/motion_io.load_model``; a URDF the file does not list keeps its own ranges.
    """
    for name, (lower, upper) in core_joint_limits(Path(urdf_path)).items():
        index = model.joints[model.getJointId(name)].idx_q
        model.lowerPositionLimit[index] = max(model.lowerPositionLimit[index], lower)
        model.upperPositionLimit[index] = min(model.upperPositionLimit[index], upper)
    return model


def load_urdf(urdf_path: Path) -> tuple[pin.Model, dict[str, dict]]:
    """Load the kinematic model and the capsule collision model of a rby1-sdk URDF.

    Returns:
        The pinocchio model, with the joint ranges the robot's core enforces (:func:`apply_core_joint_limits`),
        and, per link name, its capsule: segment end points in the link frame, radius, and the
        ``coltype``/``colaffinity`` collision bit masks.
    """
    root = ElementTree.parse(urdf_path).getroot()
    capsules = {}
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            capsule = collision.find("geometry/capsule")
            if capsule is None:
                continue
            origin = collision.find("origin")
            center = np.array([float(value) for value in origin.get("xyz").split()])
            axis = Rotation.from_euler("xyz", [float(value) for value in origin.get("rpy").split()]).apply([0, 0, 1])
            half = 0.5 * float(capsule.get("length"))
            capsules[link.get("name")] = {
                "p0": center - half * axis,
                "p1": center + half * axis,
                "radius": float(capsule.get("radius")),
                "coltype": int(capsule.get("coltype", 0)),
                "colaffinity": int(capsule.get("colaffinity", 0)),
            }
    # geometry and incomplete limit tags are irrelevant for kinematics but break strict parsers
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                link.remove(element)
    for limit in root.iter("limit"):
        limit.attrib.setdefault("effort", "0")
        limit.attrib.setdefault("velocity", "0")
    model = pin.buildModelFromXML(ElementTree.tostring(root, encoding="unicode"))
    return apply_core_joint_limits(model, urdf_path), capsules


def arm_sampling_bounds(
    model: pin.Model, joint_margin: float, limit_factor: float, joint_range: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds [rad] the right arm joints are drawn between.

    Args:
        model: Model from :func:`load_urdf`.
        joint_margin: Distance kept from the joint limits [rad].
        limit_factor: Fraction of each joint range, about its midpoint, that may be used.
        joint_range: Largest distance from :data:`RIGHT_ARM_WORK_POSE` [rad].
    """
    arm_idx_q = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINT_NAMES]
    # stay inside both the absolute margin and the soft joint limits of the reach environment
    limit_lower, limit_upper = model.lowerPositionLimit[arm_idx_q], model.upperPositionLimit[arm_idx_q]
    middle, half_range = 0.5 * (limit_lower + limit_upper), 0.5 * limit_factor * (limit_upper - limit_lower)
    lower = np.maximum(limit_lower + joint_margin, middle - half_range)
    upper = np.minimum(limit_upper - joint_margin, middle + half_range)
    # stay on the arm configurations around the work pose
    work_pose = np.array(RIGHT_ARM_WORK_POSE)
    return np.maximum(lower, work_pose - joint_range), np.minimum(upper, work_pose + joint_range)


def segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Return the distance between segments ``p0-p1`` and ``q0-q1``, batched over the first axis."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = np.einsum("...i,...i", d1, d1)
    e = np.einsum("...i,...i", d2, d2)
    f = np.einsum("...i,...i", d2, r)
    b = np.einsum("...i,...i", d1, d2)
    c = np.einsum("...i,...i", d1, r)
    eps = 1e-12
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0.0, 1.0), 0.0)
    t = np.where(e > eps, (b * s + f) / np.maximum(e, eps), 0.0)
    s = np.where(t < 0.0, np.clip(-c / np.maximum(a, eps), 0.0, 1.0), s)
    s = np.where(t > 1.0, np.clip((b - c) / np.maximum(a, eps), 0.0, 1.0), s)
    t = np.clip(t, 0.0, 1.0)
    closest = (p0 + d1 * s[..., None]) - (q0 + d2 * t[..., None])
    return np.linalg.norm(closest, axis=-1)


def sample_reachable_poses(
    job: tuple[int, int, argparse.Namespace, Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Draw joint configurations and return the ones that pass every filter.

    Args:
        job: Random seed, number of configurations to draw, parsed command-line arguments and the
            path of the reference URDF.

    Returns:
        Joint positions, tool point positions and wrist rotation matrices of the kept samples, and the
        number of samples left after each filter.
    """
    seed, num_samples, args, urdf_path = job
    model, capsules = load_urdf(urdf_path)
    data = model.createData()
    rng = np.random.default_rng(seed)

    q_fixed = pin.neutral(model)
    for name, value in {**TORSO_READY_POSE, **LEFT_ARM_WORK_POSE}.items():
        q_fixed[model.joints[model.getJointId(name)].idx_q] = value
    arm_idx_q = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINT_NAMES]
    lower, upper = arm_sampling_bounds(model, args.joint_margin, args.limit_factor, args.joint_range)

    # links of the moving arm that carry a capsule, and the joints whose frames they share
    arm_links = [name for name in capsules if name.startswith("link_right_arm_")]
    arm_joint_ids = [model.getJointId(name.replace("link_", "")) for name in arm_links]
    ee_joint_id = model.getJointId(ARM_JOINT_NAMES[-1])
    tool_offset = np.array(TOOLS[args.tool]["offset"])
    obstacle_names = [name for name in capsules if name not in arm_links]
    if args.tool == "fingertip":
        # the gripper moves with the wrist link and collides like the link it is mounted next to
        masks = {key: capsules["link_right_arm_5"][key] for key in ("coltype", "colaffinity")}
        gripper = {"p0": np.array(GRIPPER_CAPSULE["p0"]), "p1": np.array(GRIPPER_CAPSULE["p1"])}
        capsules = {**capsules, "gripper_right": {**gripper, "radius": GRIPPER_CAPSULE["radius"], **masks}}
        arm_links.append("gripper_right")
        arm_joint_ids.append(ee_joint_id)

    # static obstacles in the base frame: capsules of the torso and the left arm, plus the head sphere
    pin.forwardKinematics(model, data, q_fixed)
    pin.updateFramePlacements(model, data)
    obstacles = []
    for name in obstacle_names:
        capsule = capsules[name]
        placement = data.oMf[model.getFrameId(name)]
        obstacles.append(
            {**capsule, "name": name, "p0": placement.act(capsule["p0"]), "p1": placement.act(capsule["p1"])}
        )
    head_center = data.oMf[model.getFrameId(HEAD_SPHERE["link"])].act(np.array(HEAD_SPHERE["center"]))
    pairs = [
        (i, j)
        for i, link in enumerate(arm_links)
        for j, obstacle in enumerate(obstacles)
        if (capsules[link]["coltype"] & obstacle["colaffinity"])
        or (obstacle["coltype"] & capsules[link]["colaffinity"])
    ]

    nominal = Rotation.from_euler("xyz", NOMINAL_RPY)
    region = np.array(args.region).reshape(3, 2)
    kept_q, kept_pos, kept_rot = [], [], []
    counts = {"sampled": 0, "in_region": 0, "in_cone": 0, "collision_free": 0}
    q = q_fixed.copy()
    while counts["sampled"] < num_samples:
        n = min(100_000, num_samples - counts["sampled"])
        q_arm = rng.uniform(lower, upper, size=(n, 7))
        ee_pos = np.empty((n, 3))
        ee_rot = np.empty((n, 3, 3))
        link_pos = np.empty((n, len(arm_links), 3))
        link_rot = np.empty((n, len(arm_links), 3, 3))
        for k in range(n):
            q[arm_idx_q] = q_arm[k]
            pin.forwardKinematics(model, data, q)
            ee_pos[k] = data.oMi[ee_joint_id].translation
            ee_rot[k] = data.oMi[ee_joint_id].rotation
            for index, joint_id in enumerate(arm_joint_ids):
                link_pos[k, index] = data.oMi[joint_id].translation
                link_rot[k, index] = data.oMi[joint_id].rotation
        counts["sampled"] += n
        tool_pos = ee_pos + ee_rot @ tool_offset

        keep = np.all((tool_pos >= region[:, 0]) & (tool_pos <= region[:, 1]), axis=1)
        counts["in_region"] += int(keep.sum())
        keep &= (nominal.inv() * Rotation.from_matrix(ee_rot)).magnitude() <= args.max_angle
        counts["in_cone"] += int(keep.sum())

        idx = np.flatnonzero(keep)
        clearance = np.full(len(idx), np.inf)
        ends = {}
        for i, link in enumerate(arm_links):
            p0 = link_pos[idx, i] + link_rot[idx, i] @ capsules[link]["p0"]
            p1 = link_pos[idx, i] + link_rot[idx, i] @ capsules[link]["p1"]
            ends[i] = (p0, p1)
            # every arm capsule must stay clear of the head
            head = np.broadcast_to(head_center, p0.shape)
            distance = segment_distance(p0, p1, head, head) - capsules[link]["radius"] - HEAD_SPHERE["radius"]
            clearance = np.minimum(clearance, distance)
        for i, j in pairs:
            p0, p1 = ends[i]
            o0 = np.broadcast_to(obstacles[j]["p0"], p0.shape)
            o1 = np.broadcast_to(obstacles[j]["p1"], p0.shape)
            distance = segment_distance(p0, p1, o0, o1) - capsules[arm_links[i]]["radius"] - obstacles[j]["radius"]
            clearance = np.minimum(clearance, distance)
        free = idx[clearance >= args.clearance]
        counts["collision_free"] += len(free)
        kept_q.append(q_arm[free])
        kept_pos.append(tool_pos[free])
        kept_rot.append(ee_rot[free])
    counts["checked_pairs"] = [f"{arm_links[i]} <-> {obstacles[j]['name']}" for i, j in pairs]
    return np.concatenate(kept_q), np.concatenate(kept_pos), np.concatenate(kept_rot), counts


def main() -> None:
    """Build the bank and print a summary of the covered workspace."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["a", "m"], default="m", help="Robot model.")
    parser.add_argument(
        "--tool", choices=sorted(TOOLS), default="fingertip", help="Commanded point: gripper fingertips or wrist."
    )
    parser.add_argument("--num_samples", type=int, default=200_000_000, help="Joint configurations to draw.")
    parser.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="Worker processes.")
    parser.add_argument("--joint_margin", type=float, default=0.15, help="Distance kept from joint limits [rad].")
    parser.add_argument(
        "--limit_factor",
        type=float,
        default=0.95,
        help="Fraction of each joint range, about its midpoint, that may be used. Must not exceed the"
        " soft joint position limit factor of the reach environment.",
    )
    parser.add_argument(
        "--joint_range",
        type=float,
        default=1.0,
        help="Largest distance of a joint from the work pose [rad]. Keeps the bank to poses that are"
        " reachable without changing the arm configuration, e.g. flipping the elbow or the wrist.",
    )
    parser.add_argument("--clearance", type=float, default=0.03, help="Minimum self-collision clearance [m].")
    parser.add_argument(
        "--max_angle", type=float, default=0.9, help="Maximum deviation from the nominal orientation [rad]."
    )
    parser.add_argument(
        "--region",
        type=float,
        nargs=6,
        default=None,
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
        help="Region of the tool point position in the base frame [m]. Defaults to the tool's region.",
    )
    parser.add_argument("--voxel_size", type=float, default=0.05, help="Position voxel edge length [m].")
    parser.add_argument("--per_voxel", type=int, default=24, help="Poses kept per occupied voxel.")
    parser.add_argument("--min_per_voxel", type=int, default=24, help="Samples a voxel needs to count as reachable.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output", type=Path, default=None, help="Output file. Defaults to the package asset directory."
    )
    args = parser.parse_args()
    args.region = list(args.region or TOOLS[args.tool]["region"])

    urdf_path = ASSET_DIR / "urdf" / f"rby1_{args.model}_v1.2.urdf"
    output = args.output or ASSET_DIR / "workspace" / f"reach_bank_{args.model}_right.npz"
    rng = np.random.default_rng(args.seed)
    nominal = Rotation.from_euler("xyz", NOMINAL_RPY)
    region = np.array(args.region).reshape(3, 2)

    start = time.time()
    per_worker = math.ceil(args.num_samples / args.num_workers)
    jobs = [(args.seed + 1 + index, per_worker, args, urdf_path) for index in range(args.num_workers)]
    with multiprocessing.Pool(args.num_workers) as pool:
        results = pool.map(sample_reachable_poses, jobs)
    q_all = np.concatenate([result[0] for result in results])
    pos_all = np.concatenate([result[1] for result in results])
    rot_all = np.concatenate([result[2] for result in results])
    counts = {
        key: sum(result[3][key] for result in results) for key in ("sampled", "in_region", "in_cone", "collision_free")
    }
    num_pairs = len(results[0][3]["checked_pairs"])
    print(f"[collision] {num_pairs} capsule pairs from the URDF collision masks, plus a head sphere")
    print(f"[sampling] {counts} in {time.time() - start:.0f} s with {args.num_workers} workers")

    # thin to a fixed number per voxel and drop sparsely reached voxels
    shape = np.ceil((region[:, 1] - region[:, 0]) / args.voxel_size - 1e-9).astype(int)
    voxel = np.clip(((pos_all - region[:, 0]) / args.voxel_size).astype(int), 0, shape - 1)
    flat = np.ravel_multi_index(voxel.T, shape)
    order = rng.permutation(len(flat))
    flat_sorted = flat[order]
    sort = np.argsort(flat_sorted, kind="stable")
    order, flat_sorted = order[sort], flat_sorted[sort]
    first = np.r_[0, np.flatnonzero(np.diff(flat_sorted)) + 1]
    sizes = np.diff(np.r_[first, len(flat_sorted)])
    rank = np.arange(len(flat_sorted)) - np.repeat(first, sizes)
    reachable = np.repeat(sizes >= args.min_per_voxel, sizes)
    selected = order[reachable & (rank < args.per_voxel)]
    occupancy = np.zeros(shape, dtype=bool)
    occupancy.flat[flat_sorted[first][sizes >= args.min_per_voxel]] = True

    quat = Rotation.from_matrix(rot_all[selected]).as_quat()  # xyzw
    quat *= np.where(quat[:, 3:4] < 0.0, -1.0, 1.0)
    metadata = {
        "model": args.model,
        "urdf_sha256": hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
        "frame": "base",
        "ee_link": EE_LINK_NAME,
        "tool": args.tool,
        "tool_offset": list(TOOLS[args.tool]["offset"]),
        "joint_names": ARM_JOINT_NAMES,
        "fixed_joint_positions": {**TORSO_READY_POSE, **LEFT_ARM_WORK_POSE},
        "nominal_rpy": NOMINAL_RPY,
        "max_orientation_angle": args.max_angle,
        "joint_margin": args.joint_margin,
        "limit_factor": args.limit_factor,
        "joint_range": args.joint_range,
        "clearance": args.clearance,
        "region": args.region,
        "voxel_size": args.voxel_size,
        "per_voxel": args.per_voxel,
        "min_per_voxel": args.min_per_voxel,
        "num_samples": args.num_samples,
        "seed": args.seed,
        # banks written before this key sampled the ranges of the URDF copy they were built from (see urdf_sha256)
        "core_joint_limits": {name: list(bounds) for name, bounds in core_joint_limits(urdf_path).items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        position=pos_all[selected].astype(np.float32),
        quaternion_xyzw=quat.astype(np.float32),
        joint_position=q_all[selected].astype(np.float32),
        voxel_origin=region[:, 0].astype(np.float32),
        voxel_size=np.float32(args.voxel_size),
        voxel_occupancy=occupancy,
        nominal_quaternion_xyzw=nominal.as_quat().astype(np.float32),
        max_orientation_angle=np.float32(args.max_angle),
        metadata=json.dumps(metadata),
    )

    volume = occupancy.sum() * args.voxel_size**3 * 1000.0
    occupied = np.argwhere(occupancy)
    low = region[:, 0] + occupied.min(axis=0) * args.voxel_size
    high = region[:, 0] + (occupied.max(axis=0) + 1) * args.voxel_size
    size_mb = output.stat().st_size / 1e6
    deviation = math.degrees(np.median((nominal.inv() * Rotation.from_quat(quat)).magnitude()))
    print(f"[bank] {len(selected)} poses in {int(occupancy.sum())} voxels = {volume:.1f} L")
    print(f"    wrote {output} ({size_mb:.2f} MB)")
    extent = "  ".join(f"{axis} [{low[i]:.2f}, {high[i]:.2f}]" for i, axis in enumerate("xyz"))
    print(f"    extent {extent} m")
    limit = math.degrees(args.max_angle)
    print(f"    orientation deviation from nominal: median {deviation:.1f} deg, limit {limit:.1f} deg")
    print("    occupancy per z slice (rows: y from low to high, columns: x from low to high)")
    for k in range(shape[2]):
        if occupancy[:, :, k].any():
            rows = "  ".join(
                "".join("#" if occupancy[i, j, k] else "." for i in range(shape[0])) for j in range(shape[1])
            )
            print(f"    z={region[2, 0] + (k + 0.5) * args.voxel_size:.3f}  {rows}")


if __name__ == "__main__":
    main()
