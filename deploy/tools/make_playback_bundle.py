#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Make a dance bundle without a policy, for the playback stage, from a motion file.

The control settings are those of the rby1_lab dance task (``tasks/dance/config/rby1/dance_env_cfg.py``);
keep the two in step. A bundle exported from a trained policy carries the same block.

.. code-block:: bash

    python3 tools/make_playback_bundle.py --motion ../src/rby1_lab/assets/data/motions/test_groove.npz \
        --output bundles/dance_test_groove_playback
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

JOINT_NAMES = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
READY = {
    "torso_1": 0.1, "torso_2": -0.2, "torso_3": 0.1,
    "right_arm_0": 0.2, "right_arm_1": -0.2, "right_arm_3": -1.0, "right_arm_5": 0.7,
    "left_arm_0": 0.2, "left_arm_1": 0.2, "left_arm_3": -1.0, "left_arm_5": 0.7,
}  # fmt: skip
URDF_VELOCITY_LIMIT = {
    r"torso_[0-2]": 2.0944,
    r"torso_[3-5]": 3.1416,
    r".*_arm_[0-3]": 3.1416,
    r".*_arm_[4-5]": 6.2832,
    r".*_arm_6": 2.0944,
    r"head_[0-1]": 3.14,
}
VELOCITY_LIMIT = {
    r"torso_[0-2]": 1.9,
    r"torso_[3-5]": 2.8,
    r".*_arm_[0-3]": 3.1416,
    r".*_arm_[4-5]": 6.2832,
    r".*_arm_6": 2.0944,
    r"head_[0-1]": 2.8,
}
"""Command velocity limits [rad/s], as the training environment sends them: the URDF limits for the arms, 0.9 times
them for torso and head."""
ACCELERATION_LIMIT = {r"torso_.*": 20.0, r".*_arm_.*": 80.0, r"head_.*": 80.0}


def per_joint(table: dict[str, float]) -> list[float]:
    return [next(value for pattern, value in table.items() if re.fullmatch(pattern, name)) for name in JOINT_NAMES]


def control_block(acceleration: tuple[float, float, float] | None = None) -> dict:
    """Control settings of the dance task; ``acceleration`` (torso, arm, head) [rad/s^2] overrides the default."""
    table = ACCELERATION_LIMIT
    if acceleration is not None:
        table = dict(zip(ACCELERATION_LIMIT, acceleration, strict=True))
    return {
        "rate": 100.0,
        "decision_rate": 10.0,
        "joint_names": list(JOINT_NAMES),
        "default_joint_position": [READY.get(name, 0.0) for name in JOINT_NAMES],
        "velocity_limit": per_joint(VELOCITY_LIMIT),
        "urdf_velocity_limit": per_joint(URDF_VELOCITY_LIMIT),
        "acceleration_limit": per_joint(table),
        "minimum_time": 0.05,
        "cutoff_frequency": 10.0,
        "control_hold_time": 1.0,
        "max_target_lead": 0.5,
        "se2": {
            "velocity_limit": [1.5, 1.5, 6.0],
            "wheel_speed_limit": 180.0 * 2.0 * 3.141592653589793 / 60.0,
            "wheel_radius": 0.076,
            "mecanum_lever": 0.49,
            "acceleration_limit": [4.0, 4.0, 12.0],
            "minimum_time": 0.02,
            "hold_time": 0.3,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--acceleration",
        type=float,
        nargs=3,
        default=None,
        metavar=("TORSO", "ARM", "HEAD"),
        help="Joint acceleration limits sent with every command [rad/s^2]; must match the motion's retargeting.",
    )
    args = parser.parse_args()
    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output} exists; pass --overwrite")
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    shutil.copyfile(args.motion, args.output / "motion.npz")
    contract = {
        "schema_version": 4,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "task": "Rby1Lab-Dance-RBY1-M (playback)",
        "robot": {"model": "m"},
        "motion": {"file": "motion.npz", "source": str(args.motion)},
        "control": control_block(args.acceleration),
        "policy": None,
        "sha256": {"motion.npz": hashlib.sha256((args.output / "motion.npz").read_bytes()).hexdigest()},
    }
    (args.output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
