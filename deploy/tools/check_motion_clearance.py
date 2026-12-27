#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the link clearance of a dance's reference motion with the link set the runtime checks during a dance.

Takes a motion file or a bundle directory. Prints, as JSON, the smallest link distance over the motion with its frame,
time and link pair, the frames below the gate and the link pairs involved. Exit code 0: no frame below the gate;
1: frames below it; 2: the motion cannot be checked (no robot description, one without collision shapes on the
dance's links, no rby1-sdk, a motion it cannot read, a bundle whose contract or checksums the runtime would refuse).

The gate is the motion's own clearance target, the retargeter's ``--min-distance`` written in its metadata, less the
2 mm its soft barrier lets a motion dip below it, and at least 3.8 cm; ``--threshold`` sets it instead.

The check covers the reference against a robot description (URDF), with the runtime's link set
(``dance_kinematics``); it is not the model loaded from the robot, and not the posture the robot reaches. The runtime
stops on the measured posture at 2 cm (``run_dance.py --min-link-distance``), and the robot comes closer than its
reference: crisp_v6, 3.98 cm here, was measured at 2.04-2.28 cm under the v15 policy and 2.64-2.69 cm in playback at
1x (robot 1.60, 2026-11-24).

.. code-block:: bash

    .venv/bin/python tools/check_motion_clearance.py ../src/rby1_lab/assets/data/motions/<name>.npz
    .venv/bin/python tools/check_motion_clearance.py bundles/<name>          # robot model from the bundle
    python3 tools/check_motion_clearance.py bundles/<name> --urdf <robot>.urdf  # deploy copied alone (UPC)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY_DIR))

from rby1_reach_runtime.contract import ContractError  # noqa: E402
from rby1_reach_runtime.dance_contract import (  # noqa: E402
    LEGACY_ROBOT_MODEL_VERSION,
    DanceMotion,
    hardware_version,
    load_dance_contract,
    motion_hardware_version,
)
from rby1_reach_runtime.dance_io import dance_kinematics  # noqa: E402
from rby1_reach_runtime.dance_session import DanceSafetyConfig  # noqa: E402

URDF_DIR = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf"
"""Robot descriptions of the rby1_lab repository; a deploy directory copied alone (UPC) has none, hence ``--urdf``."""

DANCE_JOINTS = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
"""Joints a dance commands, in robot order."""

WHEELS = {"m": ("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"), "a": ("right_wheel", "left_wheel")}
"""Wheel joints of each robot model; they come first in the robot's joint order (``rby1_sdk.Model_<X>``)."""

BARRIER_TOLERANCE = 0.002
"""How far below its ``--min-distance`` the retargeter's soft barrier lets a motion's clearance go [m]; crisp_v6 keeps
3.98 cm for 4 cm. The retargeter's clearance warning is meant to use the same value; deploy keeps its own literal
because it is installed alone on a UPC."""

MIN_REFERENCE_CLEARANCE = 0.038
"""Lowest default gate [m], for motions retargeted with a smaller ``--min-distance`` or without one in their metadata.
At 1x the robot came up to 1.9 cm closer than its reference (crisp_v6 under the v15 policy) and the runtime stops at
2 cm; 3.8 cm keeps crisp_v6 (3.98 cm) and holds back crisp to crisp_v5 (3.57-3.65 cm)."""

THRESHOLD_SOURCES = ("option", "motion metadata", "floor")


def robot_joint_names(robot_model: str) -> tuple[str, ...]:
    """All joints of a robot model, in the order the robot reports them (``robot.model().robot_joint_names``)."""
    return (*WHEELS[robot_model], *DANCE_JOINTS)


def read_reference(source: Path) -> tuple[DanceMotion, str | None]:
    """The reference motion of a motion file or a bundle directory, its joints in :data:`DANCE_JOINTS` order, and the
    bundle's robot model (None for a motion file).

    A bundle is checked as the runtime loads it, checksums included. Its motion file is read again by joint name: the
    contract's copy has the contract's joint order, which in a policy bundle is the policy's (Isaac articulation order).
    Raises :class:`ContractError` for a file or bundle that cannot be read.
    """
    if source.is_dir():
        contract = load_dance_contract(source)
        return DanceMotion(contract.path(contract.motion_file), DANCE_JOINTS), contract.robot_model.lower()
    return DanceMotion(source, DANCE_JOINTS), None


def reference_hardware_version(source: Path, motion: DanceMotion) -> str:
    """Hardware version the reference of :func:`read_reference` was made for: a bundle's ``robot.model_version``, a
    motion file's own record; v1.2 for one that names none, as the runtime reads it."""
    if source.is_dir():
        robot = json.loads((source / "contract.json").read_text()).get("robot", {})
        return robot.get("model_version", LEGACY_ROBOT_MODEL_VERSION)
    return motion_hardware_version(motion.metadata) or LEGACY_ROBOT_MODEL_VERSION


def retarget_min_distance(metadata: dict) -> float | None:
    """The retargeter's ``--min-distance`` of a motion [m] (metadata ``args``, where it is written as text), or None."""
    args = metadata.get("args") if isinstance(metadata, dict) else None
    try:
        value = float(args["min_distance"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def gate(metadata: dict, threshold: float | None = None) -> tuple[float, str]:
    """The clearance a reference must keep [m] and where it comes from, one of :data:`THRESHOLD_SOURCES`."""
    if threshold is not None:
        return threshold, "option"
    target = retarget_min_distance(metadata)
    if target is not None and target - BARRIER_TOLERANCE >= MIN_REFERENCE_CLEARANCE:
        return target - BARRIER_TOLERANCE, "motion metadata"
    return MIN_REFERENCE_CLEARANCE, "floor"


def clearance(
    motion: DanceMotion, dynamics, robot_joints: Sequence[str], step: int = 1
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Smallest link distance [m] and its link pair at every ``step``-th frame of a motion, the wheels at zero.

    ``motion`` comes from :func:`read_reference` (joints in :data:`DANCE_JOINTS` order); ``dynamics`` is an
    ``rby1_sdk.dynamics`` model of ``robot_joints``.
    """
    if motion.joint_pos.shape[1] != len(DANCE_JOINTS):
        raise ValueError(f"The motion has {motion.joint_pos.shape[1]} joints, not the {len(DANCE_JOINTS)} of a dance.")
    kinematics = dance_kinematics(dynamics, robot_joints)
    ids = [list(robot_joints).index(name) for name in DANCE_JOINTS]
    q = np.zeros(len(robot_joints))
    distances, pairs = [], []
    for k in range(0, len(motion.joint_pos), step):
        q[ids] = motion.joint_pos[k]
        distance, a, b = kinematics.nearest_links(q)
        distances.append(distance)
        pairs.append((a, b))
    return np.array(distances), pairs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("motion", type=Path, help="Motion file (.npz) or dance bundle directory.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"[m] Gate. Default: the motion's retargeting --min-distance less {BARRIER_TOLERANCE}, at least"
        f" {MIN_REFERENCE_CLEARANCE}.",
    )
    parser.add_argument(
        "--robot-model",
        choices=tuple(WHEELS),
        default=None,
        help="Robot model. Default: the bundle's, m for a motion file.",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=None,
        help="Robot description. Default: the repository's rby1_<model>_<version>.urdf, of the hardware version the"
        " bundle or the motion names (v1.2 if it names none).",
    )
    return parser


def cannot_check(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # every comparison with NaN is false: a NaN gate would pass any motion
    if args.threshold is not None and not math.isfinite(args.threshold):
        parser.error(f"--threshold must be a finite distance, not {args.threshold}")
    try:
        motion, bundle_model = read_reference(args.motion)
    except (ContractError, OSError) as error:
        return cannot_check(str(error))
    robot_model = args.robot_model or bundle_model or "m"
    if robot_model not in WHEELS:
        return cannot_check(f"The bundle is for robot model '{robot_model}'; pass --robot-model {'/'.join(WHEELS)}.")
    major, minor = hardware_version(reference_hardware_version(args.motion, motion))
    urdf = args.urdf or URDF_DIR / f"rby1_{robot_model}_v{major}.{minor}.urdf"
    if not urdf.is_file():
        return cannot_check(f"No robot description at {urdf}; pass the robot's URDF with --urdf.")
    try:
        import rby1_sdk
    except ImportError as error:
        return cannot_check(f"rby1-sdk cannot be imported ({error}); it builds the robot model.")
    robot_joints = robot_joint_names(robot_model)
    try:
        robot_class = getattr(rby1_sdk.dynamics, f"Robot_{len(robot_joints)}")
        dynamics = robot_class(rby1_sdk.dynamics.load_robot_from_urdf(str(urdf), "base"))
        distances, pairs = clearance(motion, dynamics, robot_joints)
    except (RuntimeError, ValueError) as error:
        return cannot_check(
            f"Cannot check with the Model {robot_model.upper()} description {urdf}: {type(error).__name__}: {error}."
            " Pass --robot-model for the description's robot model, and a description without gripper joints."
        )
    # nearest_links reports inf when no moving link has a collision shape, and inf passes any gate
    unchecked = int((~np.isfinite(distances)).sum())
    if unchecked:
        return cannot_check(
            f"{urdf} has no collision shapes for the dance's links ({unchecked} of {len(distances)} frames without a"
            " link pair); pass a description with collision shapes."
        )

    metadata = motion.metadata if isinstance(motion.metadata, dict) else {}
    threshold, threshold_source = gate(metadata, args.threshold)
    close = distances < threshold
    nearest = int(np.argmin(distances))
    reported = metadata.get("min_link_distance_m")
    report = {
        "robot_description": urdf.name,
        "frames": len(distances),
        "min_distance_m": round(float(distances.min()), 4),
        "frames_below_threshold": int(close.sum()),
        "pairs_below_threshold": collections.Counter(
            f"{a}-{b}" for (a, b), c in zip(pairs, close, strict=True) if c
        ).most_common(6),
        "threshold_m": round(threshold, 6),
        "threshold_source": threshold_source,
        "min_at_frame": nearest,
        "min_at_time_s": round(nearest / motion.fps, 3),
        "min_pair": "-".join(pairs[nearest]),
        "retarget_min_distance_m": retarget_min_distance(metadata),
        # JSON true would pass as a number; NaN and Infinity are not JSON
        "retarget_reported_min_m": reported if type(reported) in (int, float) and math.isfinite(reported) else None,
        "runtime_stop_m": DanceSafetyConfig().min_link_distance,
    }
    print(json.dumps(report, indent=1, allow_nan=False))
    return 1 if close.any() else 0


if __name__ == "__main__":
    sys.exit(main())
