# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build a fixed sequence of reach targets from the reachable pose bank.

The poses are those of the bank's commanded point (the gripper's tool centre point or the wrist link; the
bank's metadata names it and the file repeats it, so a runtime can refuse targets for another point).

The sequence is a random walk over bank poses: it starts next to the tool pose of the work posture
and every pose is a short step from the previous one, so that the arm can reach each target within
a few seconds. All poses stay within a distance and a tilt of the start. The same file drives the
simulation and the robot, which makes their motions directly comparable.

The poses are written in the frame of the link the arms are mounted on, ``link_torso_5``. The bank
holds poses in the root frame of the robot with the torso where the reach tasks leave it. What
the arm does for a pose depends only on the pose relative to that link, so a file in its frame
gives the same arm motion on either robot model and with any torso posture.

.. code-block:: bash

    uv run --extra isaacsim python tools/workspace/build_reach_sequence.py

    # play it in simulation, three seconds per target (at exactly 3.0 the target changes one step late)
    uv run --extra isaacsim isaaclab play --task Rby1Lab-Deploy-Reach-RBY1-M --checkpoint <model.pt> \\
        --num_envs 1 env.episode_length_s=200 \\
        env.commands.ee_pose.bank_path=$PWD/deploy/targets/reach_sequence_m_right.npz \\
        env.commands.ee_pose.sequential=true env.commands.ee_pose.frame_body_name=link_torso_5 \\
        "env.commands.ee_pose.resampling_time_range=[2.999,2.999]"

    # run it on the robot (in deploy/)
    python3 run_reach.py ... --mode control --target sequence \\
        --target-file targets/reach_sequence_m_right.npz --hold-time 3

Pass ``--frame base`` for a file in the root frame of the bank's robot model, like the bank itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reach_bank import ARM_JOINT_NAMES, RIGHT_ARM_WORK_POSE, TORSO_READY_POSE, load_urdf  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BANK_DIR = PROJECT_ROOT / "src" / "rby1_lab" / "assets" / "data" / "robots" / "rby1" / "workspace"
URDF_DIR = BANK_DIR.parent / "urdf"

ROOT_FRAME = "base"
POLICY_FRAME = "link_torso_5"
"""Link the arms are mounted on. The deployment policy observes its target in this frame."""


def rotation_angle(quaternions: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Return the angle of the rotation between unit quaternions and one unit quaternion [rad]."""
    return 2.0 * np.arccos(np.clip(np.abs(quaternions @ quaternion), 0.0, 1.0))


def kinematic_model(model: str) -> pin.Model:
    """Return the kinematic tree of a robot model's URDF with the joint ranges the robot's core enforces."""
    return load_urdf(URDF_DIR / f"rby1_{model}_v1.2.urdf")[0]


def within_joint_ranges(robot: pin.Model, joint_names: list[str], joint_positions: np.ndarray) -> np.ndarray:
    """Return which rows of ``joint_positions`` (N, J) lie inside the model's ranges of ``joint_names``.

    A bank written before the core's ranges were applied can hold poses the robot refuses; they must not
    become targets.
    """
    idx_q = [robot.joints[robot.getJointId(name)].idx_q for name in joint_names]
    lower, upper = robot.lowerPositionLimit[idx_q], robot.upperPositionLimit[idx_q]
    return np.all((joint_positions >= lower) & (joint_positions <= upper), axis=1)


def work_pose_tool_position(model: str, tool_offset: np.ndarray) -> np.ndarray:
    """Return the tool point position at the work posture in the base frame, posture as in the bank [m]."""
    robot = kinematic_model(model)
    data = robot.createData()
    q = pin.neutral(robot)
    for name, value in {**TORSO_READY_POSE, **dict(zip(ARM_JOINT_NAMES, RIGHT_ARM_WORK_POSE, strict=True))}.items():
        q[robot.joints[robot.getJointId(name)].idx_q] = value
    pin.forwardKinematics(robot, data, q)
    wrist = data.oMi[robot.getJointId(ARM_JOINT_NAMES[-1])]
    return np.asarray(wrist.translation + wrist.rotation @ tool_offset)


def policy_frame_position(model: str) -> np.ndarray:
    """Return the position of the policy frame in the root frame as the reach tasks hold the torso [m].

    The tasks neither reset nor command the torso joints, which leaves them at zero. In that
    posture the policy frame is not rotated against the root frame.
    """
    robot = kinematic_model(model)
    data = robot.createData()
    pin.framesForwardKinematics(robot, data, pin.neutral(robot))
    placement = data.oMf[robot.getFrameId(POLICY_FRAME)]
    if not np.allclose(placement.rotation, np.eye(3), atol=1.0e-9):
        raise RuntimeError(f"'{POLICY_FRAME}' is rotated against '{ROOT_FRAME}' in the posture of the reach tasks.")
    return np.array(placement.translation)


def main() -> None:
    """Build the sequence and print it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["a", "m"], default="m", help="Robot model of the bank.")
    parser.add_argument("--count", type=int, default=20, help="Number of poses.")
    parser.add_argument("--radius", type=float, default=0.25, help="Largest distance from the start [m].")
    parser.add_argument("--max_tilt", type=float, default=0.5, help="Largest rotation from the first pose [rad].")
    parser.add_argument("--min_step", type=float, default=0.08, help="Smallest distance between two poses [m].")
    parser.add_argument("--max_step", type=float, default=0.18, help="Largest distance between two poses [m].")
    parser.add_argument("--min_turn", type=float, default=0.0, help="Smallest rotation between two poses [rad].")
    parser.add_argument("--max_turn", type=float, default=0.35, help="Largest rotation between two poses [rad].")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--frame", choices=[POLICY_FRAME, ROOT_FRAME], default=POLICY_FRAME, help="Frame the poses are written in."
    )
    parser.add_argument("--output", type=Path, default=None, help="Output file. Defaults to deploy/targets/.")
    args = parser.parse_args()

    bank_path = BANK_DIR / f"reach_bank_{args.model}_right.npz"
    output = args.output or PROJECT_ROOT / "deploy" / "targets" / f"reach_sequence_{args.model}_right.npz"
    with np.load(bank_path) as bank:
        positions = bank["position"].astype(np.float64)
        quaternions = bank["quaternion_xyzw"].astype(np.float64)
        nominal = bank["nominal_quaternion_xyzw"].astype(np.float64)
        joint_positions = bank["joint_position"].astype(np.float64)
        bank_metadata = json.loads(str(bank["metadata"]))
    # banks without a tool are wrist banks
    tool = bank_metadata.get("tool", "wrist")
    tool_offset = np.array(bank_metadata.get("tool_offset", (0.0, 0.0, 0.0)), dtype=np.float64)
    rng = np.random.default_rng(args.seed)
    center = work_pose_tool_position(args.model, tool_offset)
    allowed = within_joint_ranges(
        kinematic_model(args.model), bank_metadata.get("joint_names", ARM_JOINT_NAMES), joint_positions
    )
    if not allowed.any():
        # argmin over no allowed pose would silently start at an out-of-range pose
        raise RuntimeError(f"No pose of {bank_path} lies inside the core's ranges. Rebuild it: build_reach_bank.py.")
    if not allowed.all():
        print(f"[sequence] skipping {int((~allowed).sum())} of {len(allowed)} bank poses outside the core's ranges")

    # start at the bank pose closest to the work posture: next to its tool position, upright orientation
    closeness = np.linalg.norm(positions - center, axis=1) + 0.1 * rotation_angle(quaternions, nominal)
    start = int(np.argmin(np.where(allowed, closeness, np.inf)))
    in_region = (
        allowed
        & (np.linalg.norm(positions - center, axis=1) <= args.radius)
        & (rotation_angle(quaternions, quaternions[start]) <= args.max_tilt)
    )
    sequence = [start]
    while len(sequence) < args.count:
        current = sequence[-1]
        distance = np.linalg.norm(positions - positions[current], axis=1)
        turn = rotation_angle(quaternions, quaternions[current])
        candidates = in_region & (distance >= args.min_step) & (distance <= args.max_step)
        candidates &= (turn >= args.min_turn) & (turn <= args.max_turn)
        candidates[sequence] = False
        if not candidates.any():
            raise RuntimeError(f"No pose left to step to after {len(sequence)} poses. Relax the step limits.")
        sequence.append(int(rng.choice(np.flatnonzero(candidates))))

    # the bank is in the root frame; the walk above does not depend on the frame
    if args.frame == POLICY_FRAME:
        offset = policy_frame_position(args.model)
        positions, center = positions - offset, center - offset
    metadata = {
        "bank": bank_path.name,
        "frame": args.frame,
        "ee_link": bank_metadata["ee_link"],
        "tool": tool,
        "tool_offset": tool_offset.tolist(),
        "start": "bank pose closest to the tool pose of the work posture",
        **{key: value for key, value in vars(args).items() if key != "output"},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        position=positions[sequence].astype(np.float32),
        quaternion_xyzw=quaternions[sequence].astype(np.float32),
        bank_index=np.array(sequence),
        metadata=json.dumps(metadata),
    )
    print(f"[sequence] {len(sequence)} poses from {bank_path.name} in the frame '{args.frame}' -> {output}")
    print("   #        x        y        z   step [cm]   turn [deg]   from start [cm]")
    for k, index in enumerate(sequence):
        previous = sequence[k - 1] if k else index
        step = np.linalg.norm(positions[index] - positions[previous]) * 100.0
        turn = np.degrees(rotation_angle(quaternions[index][None], quaternions[previous])[0])
        away = np.linalg.norm(positions[index] - center) * 100.0
        x, y, z = positions[index]
        print(f"  {k + 1:2d}  {x:7.3f}  {y:7.3f}  {z:7.3f}  {step:10.1f}  {turn:11.1f}  {away:15.1f}")


if __name__ == "__main__":
    main()
