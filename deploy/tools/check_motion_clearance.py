#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check a dance motion against the robot's own collision model, as the runtime does before every command.

Prints the smallest link distance over the motion, the frames below a threshold and the link pairs
involved. Uses rby1-sdk's dynamics model built from the project's URDF (the model the runtime loads from
the robot), so a motion that passes here passes the runtime's self-collision check.

.. code-block:: bash

    .venv/bin/python tools/check_motion_clearance.py ../src/rby1_lab/assets/data/motions/<name>.npz
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY_DIR))

from rby1_reach_runtime.dance_contract import DanceMotion  # noqa: E402
from rby1_reach_runtime.kinematics import RobotKinematics  # noqa: E402

URDF = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"
ROBOT_JOINTS = (
    *("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"),
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
MOVING = ("link_right_arm_", "link_left_arm_", "ee_", "link_head_")


def clearance(motion_path: Path, step: int = 1) -> tuple[np.ndarray, list[tuple[str, str]]]:
    import rby1_sdk

    dynamics = rby1_sdk.dynamics.Robot_26(rby1_sdk.dynamics.load_robot_from_urdf(str(URDF), "base"))
    kinematics = RobotKinematics(
        dynamics, ROBOT_JOINTS, "base", "link_right_arm_6", "link_torso_5", moving_link_prefixes=MOVING
    )
    motion = DanceMotion(motion_path, ROBOT_JOINTS[4:])
    distances, pairs = [], []
    q = np.zeros(len(ROBOT_JOINTS))
    for k in range(0, len(motion.joint_pos), step):
        q[4:] = motion.joint_pos[k]
        distance, a, b = kinematics.nearest_links(q)
        distances.append(distance)
        pairs.append((a, b))
    return np.array(distances), pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("motion", type=Path)
    parser.add_argument("--threshold", type=float, default=0.04, help="[m]")
    args = parser.parse_args()
    distances, pairs = clearance(args.motion)
    close = distances < args.threshold
    report = {
        "frames": len(distances),
        "min_distance_m": round(float(distances.min()), 4),
        "frames_below_threshold": int(close.sum()),
        "pairs_below_threshold": collections.Counter(
            f"{a}-{b}" for (a, b), c in zip(pairs, close, strict=False) if c
        ).most_common(6),
    }
    print(json.dumps(report, indent=1))
    sys.exit(0 if not close.any() else 1)


if __name__ == "__main__":
    main()
