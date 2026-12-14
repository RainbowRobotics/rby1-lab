# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Derive the gravity-subtracted effort limits of the Reach and Gear impedance arm from a URDF (read-only).

The Reach and Gear tasks simulate the right arm's joint impedance controller without gravity. The robot's
controller spends part of the commanded torque limit (``IMPEDANCE_TORQUE_LIMIT``, 70/70/70/40/15/15/20 N*m) on
gravity compensation, so each task's simulated effort limit is that limit minus the largest gravity torque over
the poses the task reaches (``_ARM_IMPEDANCE_LAW`` in ``rby1_lab/assets/robots/rby1.py`` for Reach,
``GEAR_ARM_EFFORT_LIMITS`` in the gear task's ``joint_pos_env_cfg.py``). This tool evaluates that rule on a pose
file and prints it next to the configured constants. It writes nothing and changes no constant.

* Reach (the default): the shipped reach bank, its arm joint positions and the postures it holds fixed.
* Gear: an output file of ``tools/workspace/gear_workspace.py`` (its reachable cells) through ``--poses``, with
  ``--payload_mass`` for the gear held at the gripper's tool centre point. The 2026-10-19 constants hold the large
  gear, 47 g (``--payload_mass 0.047``, ``docs/gear_assembly_implementation.md`` G0), on the cells of
  ``gear_workspace.py --torso zero``. No cells file is shipped, so one has to be generated first. The gear
  constants also lower right_arm_1 to the placements of ``GEAR_BASE_POSITION``, which this tool does not model.

Both sets of constants were derived on the URDF masses before 2026-11-27 (rby1-sdk 610870a, the same link masses
as the robot core's 300a585). Pass that URDF with ``--urdf`` to see the derivation they came from, for example the
copy ``tools/assets/build_rby1_usd.py`` caches under
``~/.cache/rby1_lab/vendor/<vendor commit>/core_urdf/<core commit>/models/rby1m/urdf/model_v1.2.urdf``.

Units of right_arm_6: the arm_6 values identified on the robot for Reach and Gear (measured driver output >= 44,
armature 0.304, friction 4.03/3.14, impedance law ``"6"``) were identified with the core's old arm_6 torque constant
(0.0837 N*m/A, twice the real 0.0414). Multiply them by 0.4946 for real units (rby1-sysid
``fix/arm6-torque-constant`` 4aeb0a3, ``docs/reports/ARM6_TORQUE_CONSTANT_2026-11-27.md``). The effort limit 20
both tasks configure is the commanded impedance torque limit, not an identified value: it is real torque on a core
from 4cea75c on. An older core converts commanded arm_6 torque with the old constant, so there it probably allows
about 0.4946 x 20 N*m; that is inferred, not measured. The gravity torques here are in real units.

The tool starts no simulator. ``--extra isaacsim`` is there because ``uv run`` without it re-syncs the environment
and removes Isaac Sim (README, installation).

.. code-block:: bash

    uv run --extra isaacsim python tools/workspace/gravity_caps.py
    uv run --extra isaacsim python tools/workspace/gravity_caps.py --urdf <core URDF 300a585>
    uv run --extra isaacsim python tools/workspace/gear_workspace.py --torso zero --output <cells.npz>
    uv run --extra isaacsim python tools/workspace/gravity_caps.py --task gear --poses <cells.npz> --payload_mass 0.047
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reach_bank import (  # noqa: E402
    ARM_JOINT_NAMES,
    ASSET_DIR,
    EE_LINK_NAME,
    FINGERTIP_DEPTH,
    LEFT_ARM_WORK_POSE,
    TORSO_READY_POSE,
    load_urdf,
)

DEFAULT_POSES = ASSET_DIR / "workspace" / "reach_bank_m_right.npz"
"""Pose file of the Reach task: the reach bank the deployment runtime also uses."""

ARM6_REAL_TORQUE_SCALE = 0.0414 / 0.0837
"""Real arm_6 torque per unit of the core's old arm_6 torque [-] (rby1-sysid fix/arm6-torque-constant)."""


def load_poses(path: Path) -> tuple[str, list[str], np.ndarray, dict[str, float]]:
    """Read a reach bank or a ``gear_workspace.py`` output.

    Returns:
        The robot model (``"a"`` or ``"m"``), the names of the sampled arm joints, their positions (N, J) [rad]
        and the positions of the joints held fixed [rad]. Of a gear workspace file only the reachable cells.
    """
    with np.load(path) as data:
        metadata = json.loads(str(data["metadata"]))
        joint_positions = data["joint_position"].astype(np.float64)
        reachable = data["ok"].astype(bool) if "ok" in data.files else None
    if reachable is not None:
        # gear_workspace.py: the arm and the postures it held still are named by its options
        fixed = {
            **(TORSO_READY_POSE if metadata.get("torso") == "ready" else {}),
            **(LEFT_ARM_WORK_POSE if metadata.get("left_arm") == "work" else {}),
        }
        return metadata["model"], list(ARM_JOINT_NAMES), joint_positions[reachable], fixed
    return metadata["model"], list(metadata["joint_names"]), joint_positions, dict(metadata["fixed_joint_positions"])


def max_gravity_torques(
    urdf_path: Path,
    joint_names: list[str],
    joint_positions: np.ndarray,
    fixed_positions: dict[str, float],
    payload_mass: float = 0.0,
) -> np.ndarray:
    """Largest absolute gravity torque [N*m] of each named joint over the poses.

    Joints neither named nor fixed stay at zero. Bodies on fixed URDF joints (the gripper on ``tool_right``)
    count with the link they hang from.

    Args:
        urdf_path: URDF of the robot.
        joint_names: Joints whose positions are given, J names.
        joint_positions: Their positions, (N, J) [rad].
        fixed_positions: Positions of other joints held fixed [rad].
        payload_mass: Point mass at the gripper's tool centre point, :data:`FINGERTIP_DEPTH` below
            ``link_right_arm_6`` [kg].
    """
    model, _ = load_urdf(urdf_path)
    if payload_mass > 0.0:
        # the URDF joint frame is the child link's frame, so the tool offset applies to the joint's body
        joint_id = model.frames[model.getFrameId(EE_LINK_NAME)].parentJoint
        payload = pin.Inertia(payload_mass, np.array([0.0, 0.0, -FINGERTIP_DEPTH]), np.zeros((3, 3)))
        model.inertias[joint_id] = model.inertias[joint_id] + payload
    data = model.createData()
    q = pin.neutral(model)
    for name, value in fixed_positions.items():
        q[model.joints[model.getJointId(name)].idx_q] = value
    idx_q = [model.joints[model.getJointId(name)].idx_q for name in joint_names]
    idx_v = [model.joints[model.getJointId(name)].idx_v for name in joint_names]
    largest = np.zeros(len(joint_names))
    for pose in joint_positions:
        q[idx_q] = pose
        np.maximum(largest, np.abs(pin.computeGeneralizedGravity(model, data, q)[idx_v]), out=largest)
    return largest


def derived_effort_limits(command_limits, max_gravity: np.ndarray) -> np.ndarray:
    """Simulated effort limit [N*m] by the tasks' rule: commanded torque limit minus the largest gravity torque."""
    return np.asarray(command_limits, dtype=np.float64) - max_gravity


def configured_limits(task: str, joint_names: list[str] = ARM_JOINT_NAMES) -> tuple[np.ndarray, np.ndarray]:
    """Commanded torque limit and configured simulated effort limit [N*m] of the right impedance arm, per joint.

    Imports the task configuration (Isaac Lab, no simulator).
    """
    from rby1_lab.assets.robots import rby1_impedance_arm_actuators
    from rby1_lab.tasks.reach.config.rby1.deploy_env_cfg import IMPEDANCE_TORQUE_LIMIT

    if task == "gear":
        from rby1_lab.tasks.gear_assembly.config.rby1.joint_pos_env_cfg import GEAR_ARM_EFFORT_LIMITS

        actuators = rby1_impedance_arm_actuators("right", effort_limits=GEAR_ARM_EFFORT_LIMITS, other_arm=False)
    else:
        actuators = rby1_impedance_arm_actuators("right", other_arm=False)
    configured = np.full(len(joint_names), np.nan)
    for actuator in actuators.values():
        for expression in actuator.joint_names_expr:
            matches = [i for i, name in enumerate(joint_names) if re.fullmatch(expression, name)]
            configured[matches] = actuator.joint_effort_limit
    if np.isnan(configured).any():
        missing = [name for name, value in zip(joint_names, configured, strict=True) if np.isnan(value)]
        raise RuntimeError(f"No impedance actuator of the {task} task drives {missing}.")
    return np.array(IMPEDANCE_TORQUE_LIMIT, dtype=np.float64), configured


def report(task: str, urdf_path: Path | None, poses_path: Path, payload_mass: float) -> dict:
    """Evaluate the rule on the poses and compare it with the task's constants."""
    model, joint_names, joint_positions, fixed = load_poses(poses_path)
    if joint_names != list(ARM_JOINT_NAMES):
        raise ValueError(f"{poses_path} samples {joint_names}, not the right arm {ARM_JOINT_NAMES}.")
    urdf_path = urdf_path or ASSET_DIR / "urdf" / f"rby1_{model}_v1.2.urdf"
    gravity = max_gravity_torques(urdf_path, joint_names, joint_positions, fixed, payload_mass)
    command, configured = configured_limits(task, joint_names)
    derived = derived_effort_limits(command, gravity)
    notes = [
        "The constants were derived on the URDF masses before 2026-11-27 (rby1-sdk 610870a = core 300a585).",
        "right_arm_6: the configured 20 is the commanded impedance torque limit, real torque on a core from 4cea75c"
        f" on and about {ARM6_REAL_TORQUE_SCALE:.4f} x 20 on an older core (inferred). The arm_6 values identified"
        " on the robot (driver output, armature, friction, impedance law '6') are in the old arm_6 torque units;"
        f" multiply by {ARM6_REAL_TORQUE_SCALE:.4f} for real units (rby1-sysid fix/arm6-torque-constant)."
        " Gravity torques are in real units.",
    ]
    if task == "gear":
        notes.append(
            "Gear: the constants hold the large gear, 47 g (--payload_mass 0.047), and lower right_arm_1 to the"
            " placements of GEAR_BASE_POSITION, which this tool does not model."
        )
    return {
        "task": task,
        "urdf": str(urdf_path),
        "urdf_sha256": hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest(),
        "poses": str(poses_path),
        "pose_count": len(joint_positions),
        "fixed_joint_positions": fixed,
        "payload_mass": payload_mass,
        "joints": [
            {
                "name": name,
                "max_gravity": round(float(gravity[i]), 3),
                "command_limit": float(command[i]),
                "derived_limit": round(float(derived[i]), 3),
                "configured_limit": float(configured[i]),
                "configured_minus_derived": round(float(configured[i] - derived[i]), 3),
            }
            for i, name in enumerate(joint_names)
        ],
        "notes": notes,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the derivation; exit status 0, 2 on a usage error."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=["reach", "gear"], default="reach", help="Constants to compare with.")
    parser.add_argument(
        "--poses", type=Path, default=None, help="Reach bank or gear_workspace.py output. Default: the reach bank."
    )
    parser.add_argument(
        "--urdf", type=Path, default=None, help="URDF. Default: the shipped URDF of the pose file's robot model."
    )
    parser.add_argument(
        "--payload_mass",
        type=float,
        default=0.0,
        help="Mass held at the gripper's tool centre point [kg]; the gear task's large gear is 0.047.",
    )
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    args = parser.parse_args(argv)
    if args.task == "gear" and args.poses is None:
        parser.error("--task gear needs --poses: an output of tools/workspace/gear_workspace.py (none is shipped)")
    if args.payload_mass < 0.0:
        parser.error("--payload_mass must not be negative")

    result = report(args.task, args.urdf, args.poses or DEFAULT_POSES, args.payload_mass)
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    print(f"[gravity caps] {result['task']}: {result['pose_count']} poses of {result['poses']}")
    print(f"  URDF {result['urdf']} (sha256 {result['urdf_sha256'][:12]}), payload {result['payload_mass']} kg")
    print(f"  {'joint':<13}{'max |g|':>9}{'command':>9}{'derived':>9}{'configured':>12}{'diff':>7}  [N*m]")
    for joint in result["joints"]:
        print(
            f"  {joint['name']:<13}{joint['max_gravity']:>9.2f}{joint['command_limit']:>9.1f}"
            f"{joint['derived_limit']:>9.1f}{joint['configured_limit']:>12.1f}{joint['configured_minus_derived']:>7.1f}"
        )
    for note in result["notes"]:
        print(f"  note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
